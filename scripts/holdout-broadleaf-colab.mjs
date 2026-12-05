import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { denseTangramHoldout } from './cutout-holdout';
import { prepareAtlas } from './cutout-baker';

const [path, source, mode] = process.argv.slice(2);
if (!path || !['cpu', 'radeon'].includes(source) || ![undefined, '--clipped'].includes(mode)) throw Error('Expected RESULT.json cpu|radeon [--clipped]');
const { payload } = JSON.parse(readFileSync(path, 'utf8'));
const atlas = source === 'cpu' ? prepareAtlas('broadleaf') : {
  albedoBytes: gunzipSync(readFileSync(new URL('broadleaf-alpha.gz', import.meta.url))),
  normalDepthBytes: gunzipSync(readFileSync(new URL('broadleaf-depth.gz', import.meta.url))),
};
console.log(JSON.stringify(await denseTangramHoldout('broadleaf', atlas.albedoBytes, atlas.normalDepthBytes,
  { quick: mode === '--clipped', injectClip: mode === '--clipped' }, payload)));
