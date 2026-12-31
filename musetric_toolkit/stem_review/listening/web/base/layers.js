import { el } from './dom.js';
import { warn } from './warning.js';

const INDEX_READER = new URL('layers-index.js', import.meta.url);
const INDEX_FORMAT = 1;
const CLEAN = 'clean';
const FILES = ['reverb', 'noise'];
const ALL_TICKED = [1, 0, 0];

function readIndex() {
  return new Promise((resolve) => {
    const reader = new Worker(INDEX_READER);
    const finish = (answer) => {
      reader.terminate();
      resolve(answer);
    };
    reader.addEventListener('message', ({ data }) => finish(data));
    reader.addEventListener('error', () => finish({ problem: 'layers-index.js did not start' }));
  });
}

export async function loadLayerIndex() {
  const { status, index, problem } = await readIndex();
  if (status === 404) return {};
  if (index?.format === INDEX_FORMAT) return index.tracks;
  const reason = problem ?? (index ? 'it is of the format ' + index.format + ', not ' + INDEX_FORMAT : 'HTTP ' + status);
  warn('No clean, reverb and noise ticks, clips/layers.json could not be read: ' + reason);
  return {};
}

export function layerFiles(index, src) {
  const found = index[src];
  return found && FILES.some((name) => found[name]) ? found : null;
}

export function layerColumns() {
  return el('div', { class: 'tlayers' });
}

export class Layers {
  constructor(files, trackName, onTick) {
    this.sources = [null, ...FILES.map((name) => files[name]?.src ?? null)];
    this.boxes = new Map([CLEAN, ...FILES.filter((name) => files[name])].map((name) => {
      const box = el('input', { type: 'checkbox', 'aria-label': trackName + ': ' + name });
      box.addEventListener('change', () => {
        box.blur();
        onTick();
      });
      return [name, box];
    }));
    this.element = layerColumns();
    this.element.append(...[...this.boxes].map(([name, box]) => el('label', { class: name }, [box, name])));
    this.reset();
  }

  get asked() {
    const ticked = (name) => (this.boxes.get(name).checked ? 1 : 0);
    const clean = ticked(CLEAN);
    return [clean, ...FILES.map((name) => (this.boxes.has(name) ? ticked(name) - clean : 0))];
  }

  show(loading) {
    this.element.classList.toggle('loading', loading);
    this.element.setAttribute('aria-busy', loading ? 'true' : 'false');
  }

  reset() {
    this.levels = ALL_TICKED;
    this.buffers = [];
    this.loading = null;
    for (const box of this.boxes.values()) box.checked = true;
    this.show(false);
  }
}
