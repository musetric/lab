import { loadMarksByEye } from './by-eye.js';
import { layerFiles, loadLayerIndex } from './layers.js';

const META_ROUTE = 'meta.json';
const MANIFEST_ROUTE = 'data/clips/manifest.json';
const MANIFEST_FORMAT = 2;
const BUILD_HINT = 'Build it with tools/listening/build_manifest.py, then reload the page.';

export class RoundError extends Error {}

async function fetchJson(route, missing) {
  const response = await fetch(route, { cache: 'no-store' });
  if (response.status === 404) throw new RoundError(missing);
  if (!response.ok) throw new RoundError('GET ' + route + ' answered HTTP ' + response.status + '.');
  return response.json();
}

function setTracks(item, built, problems) {
  return item.parts.map((part) => {
    const track = built.tracks.find((candidate) => candidate.key === part.file);
    if (!track) {
      problems.push('set ' + item.id + ' has no data for the part ' + part.file);
      return null;
    }
    return { ...track, name: part.name, kind: part.kind, sub: part.sub, about: part.about, off: part.off, now: part.now, joins: part.joins, together: part.together };
  });
}

function clipTracks(item, built, problems) {
  const track = built.tracks.find((candidate) => candidate.key === item.file);
  if (!track) {
    problems.push('clip ' + item.id + ' has no data for the file ' + item.file);
    return [null];
  }
  return [{ ...track, name: item.id, kind: 'clip' }];
}

export function joinRound(meta, manifest, layerIndex, byEye = {}) {
  const problems = [];
  const items = meta.items.map((item) => {
    const built = manifest.items[item.id];
    if (!built) {
      problems.push('item ' + item.id + ' has no data');
      return item;
    }
    const tracks = item.type === 'set' ? setTracks(item, built, problems) : clipTracks(item, built, problems);
    const layered = tracks.map((track) => track && { ...track, layerFiles: layerFiles(layerIndex, track.src) });
    return { ...item, tracks: layered, spectrogram: built.spectrogram, byEye: byEye[item.id] ?? [] };
  });
  if (problems.length) {
    throw new RoundError('clips/manifest.json in the data folder does not match the metadata: ' + problems.join('; ') + '.\n' + BUILD_HINT);
  }
  return { meta, spectrogram: manifest.spectrogram, generated: manifest.generated, items };
}

export async function loadRound() {
  const [meta, manifest, layerIndex, byEye] = await Promise.all([
    fetchJson(META_ROUTE, 'The server has no metadata file.'),
    fetchJson(MANIFEST_ROUTE, 'No clips/manifest.json in the data folder. ' + BUILD_HINT),
    loadLayerIndex(),
    loadMarksByEye()
  ]);
  if (manifest.format !== MANIFEST_FORMAT) {
    throw new RoundError('clips/manifest.json in the data folder is of an older format than this page reads. ' + BUILD_HINT);
  }
  return joinRound(meta, manifest, layerIndex, byEye);
}
