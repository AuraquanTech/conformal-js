/**
 * Verify that every shipped declaration file stays semantically compatible with
 * declarations generated from the JavaScript implementation's JSDoc. One pair
 * per runtime module: the root entry point and each subpath export.
 *
 * The comparison is bidirectional for the value API. This catches declaration
 * drift without requiring the committed declaration file to use the compiler's
 * exact formatting or inline-vs-alias choices. Temporary files are written only
 * under the OS temp directory and are removed before exit.
 */
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, normalize, resolve } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url));
const require = createRequire(import.meta.url);
const canonical = (file) => normalize(resolve(file));
const modules = ['conformal', 'classification', 'serialization'];
const sourceFiles = modules.map((name) => resolve(root, `src/${name}.js`));
const publishedFiles = new Map(modules.map((name) => [name, resolve(root, `src/${name}.d.ts`)]));
let ts;
try {
  ts = require(resolve(root, 'node_modules/typescript'));
} catch {
  console.error('Declaration verification requires local TypeScript. Run npm ci --ignore-scripts.');
  process.exit(1);
}

const formatDiagnostics = (diagnostics) => ts.formatDiagnosticsWithColorAndContext(diagnostics, {
  getCanonicalFileName: canonical,
  getCurrentDirectory: () => root,
  getNewLine: () => '\n',
});

function sourceConfig() {
  const configFile = resolve(root, 'tsconfig.source.json');
  const loaded = ts.readConfigFile(configFile, ts.sys.readFile);
  if (loaded.error) throw new Error(formatDiagnostics([loaded.error]));
  const parsed = ts.parseJsonConfigFileContent(loaded.config, ts.sys, root, undefined, configFile);
  if (parsed.errors.length) throw new Error(formatDiagnostics(parsed.errors));
  for (const sourceFile of sourceFiles) {
    assert.ok(parsed.fileNames.some((file) => canonical(file) === canonical(sourceFile)),
      `Source program must explicitly include ${sourceFile}`);
  }
  return parsed;
}

// A module that imports './conformal.js' resolves to the neighbouring hand-written
// conformal.d.ts, which makes that file a program input. Emitting next to the
// sources would then be refused (TS5055), so declarations are emitted to a
// virtual out directory and captured in memory; nothing is written to src/.
function generateImplementationDeclarations(emitRoot) {
  const parsed = sourceConfig();
  const options = {
    ...parsed.options,
    rootDir: resolve(root, 'src'),
    outDir: emitRoot,
    noEmit: false,
    declaration: true,
    emitDeclarationOnly: true,
    declarationMap: false,
    sourceMap: false,
  };
  const program = ts.createProgram(parsed.fileNames, options);
  const errors = ts.getPreEmitDiagnostics(program)
    .filter((diagnostic) => diagnostic.category === ts.DiagnosticCategory.Error);
  assert.equal(errors.length, 0, formatDiagnostics(errors));

  const outputs = [];
  const emitted = program.emit(undefined, (name, text) => {
    if (name.endsWith('.d.ts')) outputs.push({ name, text });
  }, undefined, true);
  const emitErrors = emitted.diagnostics
    .filter((diagnostic) => diagnostic.category === ts.DiagnosticCategory.Error);
  assert.equal(emitErrors.length, 0, formatDiagnostics(emitErrors));
  assert.equal(outputs.length, modules.length,
    `Expected ${modules.length} generated declarations, got ${outputs.length}`);
  const generated = new Map();
  for (const name of modules) {
    const expected = canonical(join(emitRoot, `${name}.d.ts`));
    const output = outputs.find((candidate) => canonical(candidate.name) === expected);
    assert.ok(output, `No declaration was generated for src/${name}.js`);
    generated.set(name, output.text);
  }
  return generated;
}

function exportedTypeNames(text, fileName) {
  const source = ts.createSourceFile(fileName, text, ts.ScriptTarget.Latest, true, ts.ScriptKind.TS);
  const names = new Set();
  for (const statement of source.statements) {
    if (!ts.isTypeAliasDeclaration(statement) && !ts.isInterfaceDeclaration(statement)) continue;
    const exported = statement.modifiers?.some((modifier) => modifier.kind === ts.SyntaxKind.ExportKeyword);
    if (exported) names.add(statement.name.text);
  }
  return names;
}

function exportedObjectReadonlyShapes(text, fileName) {
  const source = ts.createSourceFile(fileName, text, ts.ScriptTarget.Latest, true, ts.ScriptKind.TS);
  const shapes = new Map();
  for (const statement of source.statements) {
    const exported = statement.modifiers?.some((modifier) => modifier.kind === ts.SyntaxKind.ExportKeyword);
    if (!exported) continue;
    let members;
    if (ts.isInterfaceDeclaration(statement)) members = statement.members;
    else if (ts.isTypeAliasDeclaration(statement) && ts.isTypeLiteralNode(statement.type)) members = statement.type.members;
    else continue;
    const properties = new Map();
    for (const member of members) {
      // A method signature and a function-typed property are the same member
      // for this comparison; JSDoc typedefs can only spell the latter.
      if (!ts.isPropertySignature(member) && !ts.isMethodSignature(member)) continue;
      const name = member.name.getText(source);
      const readonly = member.modifiers?.some((modifier) => modifier.kind === ts.SyntaxKind.ReadonlyKeyword) ?? false;
      properties.set(name, readonly);
    }
    if (properties.size) shapes.set(statement.name.text, properties);
  }
  return shapes;
}

function readonlySurfaceDrift(actualText, publishedText) {
  const actual = exportedObjectReadonlyShapes(actualText, 'generated.d.ts');
  const published = exportedObjectReadonlyShapes(publishedText, 'published.d.ts');
  const drift = [];
  for (const [typeName, actualProperties] of actual) {
    const publishedProperties = published.get(typeName);
    if (!publishedProperties) continue;
    const propertyNames = new Set([...actualProperties.keys(), ...publishedProperties.keys()]);
    for (const propertyName of propertyNames) {
      if (!actualProperties.has(propertyName)) {
        drift.push(`${typeName}.${propertyName}: published-only property`);
        continue;
      }
      if (!publishedProperties.has(propertyName)) {
        drift.push(`${typeName}.${propertyName}: missing published property`);
        continue;
      }
      if (actualProperties.get(propertyName) !== publishedProperties.get(propertyName)) {
        drift.push(`${typeName}.${propertyName}: readonly modifier differs`);
      }
    }
  }
  return drift;
}

function compatibilityDiagnostics(tempRoot, actualTexts, publishedTexts) {
  const lines = [];
  for (const name of modules) {
    const actualFile = join(tempRoot, 'actual', `${name}.d.ts`);
    const declaredFile = join(tempRoot, 'published', `${name}.d.ts`);
    mkdirSync(dirname(actualFile), { recursive: true });
    mkdirSync(dirname(declaredFile), { recursive: true });
    writeFileSync(actualFile, actualTexts.get(name), 'utf8');
    writeFileSync(declaredFile, publishedTexts.get(name), 'utf8');
    lines.push(`
import * as Actual_${name} from './actual/${name}.js';
import * as Published_${name} from './published/${name}.js';
declare const actual_${name}: typeof Actual_${name};
declare const published_${name}: typeof Published_${name};
const publishedFromActual_${name}: typeof Published_${name} = actual_${name};
const actualFromPublished_${name}: typeof Actual_${name} = published_${name};
void publishedFromActual_${name};
void actualFromPublished_${name};
`);
  }
  const contractFile = join(tempRoot, 'contract.mts');
  writeFileSync(contractFile, lines.join(''), 'utf8');

  const options = {
    strict: true,
    noEmit: true,
    target: ts.ScriptTarget.ES2020,
    module: ts.ModuleKind.NodeNext,
    moduleResolution: ts.ModuleResolutionKind.NodeNext,
    skipLibCheck: false,
    types: [],
  };
  const program = ts.createProgram([contractFile], options);
  return ts.getPreEmitDiagnostics(program)
    .filter((diagnostic) => diagnostic.category === ts.DiagnosticCategory.Error);
}

function mutateOnce(text, from, to, id) {
  assert.ok(text.includes(from), `${id}: mutation target no longer exists; update the control deliberately`);
  const changed = text.replace(from, to);
  assert.notEqual(changed, text, `${id}: mutation did not change the declaration`);
  return changed;
}

const tempRoot = mkdtempSync(join(tmpdir(), 'conformal-js-declarations-'));
try {
  const generated = generateImplementationDeclarations(join(tempRoot, 'emit'));
  const published = new Map(modules.map((name) => [name, readFileSync(publishedFiles.get(name), 'utf8')]));
  const withPublished = (name, text) => new Map(published).set(name, text);

  const generatedTypes = {};
  for (const name of modules) {
    const generatedNames = exportedTypeNames(generated.get(name), `generated/${name}.d.ts`);
    const publishedNames = exportedTypeNames(published.get(name), `published/${name}.d.ts`);
    for (const typeName of generatedNames) {
      assert.ok(publishedNames.has(typeName),
        `Published ${name}.d.ts dropped implementation type export ${typeName}`);
    }
    generatedTypes[name] = [...generatedNames].sort();
  }

  const baseline = compatibilityDiagnostics(tempRoot, generated, published);
  assert.equal(baseline.length, 0,
    `Published declarations drift from implementation:\n${formatDiagnostics(baseline)}`);

  for (const name of modules) {
    const readonlyBaseline = readonlySurfaceDrift(generated.get(name), published.get(name));
    assert.deepEqual(readonlyBaseline, [],
      `Published ${name}.d.ts readonly/property surface drifts from implementation: ${readonlyBaseline.join('; ')}`);
  }

  const returnMutation = mutateOnce(
    published.get('conformal'),
    'export function brierScore(pHat: number, y: 0 | 1): number;',
    'export function brierScore(pHat: number, y: 0 | 1): string;',
    'return-type-drift-control',
  );
  const returnErrors = compatibilityDiagnostics(tempRoot, generated, withPublished('conformal', returnMutation));
  assert.ok(returnErrors.some((diagnostic) => diagnostic.code === 2322),
    `Return-type drift control escaped detection:\n${formatDiagnostics(returnErrors)}`);

  const parameterMutation = mutateOnce(
    published.get('conformal'),
    'export function calibrate(calibScores: NumericArray, alpha: number): number;',
    'export function calibrate(calibScores: NumericArray, alpha: string): number;',
    'parameter-drift-control',
  );
  const parameterErrors = compatibilityDiagnostics(tempRoot, generated, withPublished('conformal', parameterMutation));
  assert.ok(parameterErrors.some((diagnostic) => diagnostic.code === 2322),
    `Parameter drift control escaped detection:\n${formatDiagnostics(parameterErrors)}`);

  const readonlyMutation = mutateOnce(
    published.get('conformal'),
    'export interface CalibrationSummary {\n  sampleSize: number;',
    'export interface CalibrationSummary {\n  readonly sampleSize: number;',
    'readonly-drift-control',
  );
  const readonlyErrors = readonlySurfaceDrift(generated.get('conformal'), readonlyMutation);
  assert.ok(readonlyErrors.some((message) => message.includes('CalibrationSummary.sampleSize')),
    `Readonly drift control escaped detection: ${readonlyErrors.join('; ')}`);

  // The same controls for the subpath modules: a verifier that only watched the
  // root entry point would let their declarations drift unnoticed.
  const classificationMutation = mutateOnce(
    published.get('classification'),
    'export function multiclassSet(scores: NumericArray, qHat: number | NumericArray): number[];',
    'export function multiclassSet(scores: NumericArray, qHat: number | NumericArray): string[];',
    'classification-return-type-drift-control',
  );
  const classificationErrors = compatibilityDiagnostics(tempRoot, generated,
    withPublished('classification', classificationMutation));
  assert.ok(classificationErrors.some((diagnostic) => diagnostic.code === 2322),
    `Classification drift control escaped detection:\n${formatDiagnostics(classificationErrors)}`);

  const serializationMutation = mutateOnce(
    published.get('serialization'),
    'export function deserializeThreshold(value: unknown): number;',
    'export function deserializeThreshold(value: string): number;',
    'serialization-parameter-drift-control',
  );
  const serializationErrors = compatibilityDiagnostics(tempRoot, generated,
    withPublished('serialization', serializationMutation));
  assert.ok(serializationErrors.some((diagnostic) => diagnostic.code === 2322),
    `Serialization drift control escaped detection:\n${formatDiagnostics(serializationErrors)}`);

  const subpathReadonlyMutation = mutateOnce(
    published.get('classification'),
    'readonly classCount: number;',
    'classCount: number;',
    'classification-readonly-drift-control',
  );
  const subpathReadonlyErrors = readonlySurfaceDrift(generated.get('classification'), subpathReadonlyMutation);
  assert.ok(subpathReadonlyErrors.some((message) => message.includes('ClassConditionalCalibrator.classCount')),
    `Classification readonly drift control escaped detection: ${subpathReadonlyErrors.join('; ')}`);

  console.log(JSON.stringify({
    status: 'PASS',
    compilerVersion: ts.version,
    modules,
    generatedDeclarationBytes: Object.fromEntries(modules.map((name) => [name, Buffer.byteLength(generated.get(name))])),
    generatedTypeExportsRequired: generatedTypes,
    compatibility: 'bidirectional',
    injectedDeclarationDriftCaught: 6,
    checks: [
      'implementation-generated declarations compatible with shipped declarations, per module',
      'implementation-generated type exports preserved, per module',
      'brierScore return-type drift rejected',
      'calibrate parameter-type drift rejected',
      'CalibrationSummary readonly drift rejected',
      'multiclassSet return-type drift rejected',
      'deserializeThreshold parameter-type drift rejected',
      'ClassConditionalCalibrator readonly drift rejected',
    ],
  }, null, 2));
} catch (error) {
  console.error(`Declaration verification failed: ${error instanceof Error ? error.message : String(error)}`);
  process.exitCode = 1;
} finally {
  rmSync(tempRoot, { recursive: true, force: true });
}
