import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';

const HERE = dirname(fileURLToPath(import.meta.url));
const { positionals, values } = parseArgs({ allowPositionals: true, options: { entry: { type: 'string', default: join(HERE, 'painter/worker.js') }, out: { type: 'string', default: 'built/painter.js' } } });
const PRODUCT = resolve(positionals[0] ?? join(HERE, '../../../../musetric'));
const SPECTROGRAM = join(PRODUCT, 'packages/spectrogram');

const viteOfProduct = createRequire(createRequire(join(SPECTROGRAM, 'package.json')).resolve('vite'));
const { rolldown } = await import(pathToFileURL(viteOfProduct.resolve('rolldown')).href);
const commit = execFileSync('git', ['-C', PRODUCT, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim();

const bundle = await rolldown({
  input: resolve(values.entry),
  platform: 'browser',
  resolve: { conditionNames: ['monorepo', 'import', 'browser'], alias: { 'product/spectrogram': join(SPECTROGRAM, 'src'), 'product/fft': join(PRODUCT, 'packages/fft/src') } }
});
await bundle.write({ file: resolve(values.out), format: 'iife', banner: `/* musetric ${commit} */` });
console.log(`${values.out}, from musetric ${commit}`);
