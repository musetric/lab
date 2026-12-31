import { dataUrl, el } from './dom.js';
import { warn } from './warning.js';

const PAINTER = new URL('built/painter.js', import.meta.url);
const SLOW = 'The picture is late…';

let painter = null;
let songs = 0;
let late = false;

function tellLate(now) {
  if (now) warn(SLOW);
  else if (late) document.getElementById('warn').hidden = true;
  late = now;
}

function startPainter(params) {
  const canvas = el('canvas');
  const worker = new Worker(PAINTER);
  painter = { canvas, worker, shows: null };
  worker.addEventListener('message', ({ data }) => {
    const shown = painter.shows?.number === data.song;
    if (data.kind === 'drawn' && shown) {
      canvas.hidden = false;
      tellLate(false);
    }
    if (data.kind === 'slow' && shown) tellLate(true);
    if (data.kind === 'trouble') warn('The spectrogram is drawn without the graphics card, so it stays rough closer up: ' + data.message);
  });
  worker.addEventListener('error', () => warn('No spectrogram: build it with tools/listening/build_painter.mjs, then reload the page.'));
  const offscreen = canvas.transferControlToOffscreen();
  worker.postMessage({ kind: 'start', canvas: offscreen, spectrogram: params }, [offscreen]);
}

export class Spectrogram {
  constructor(params, source, tracks, duration) {
    this.params = params;
    this.source = source;
    this.layout = { tracks: tracks.map((track) => ({ offset: track.offset, frames: track.frames })), sum: source.sum ?? null, rate: source.rate };
    this.frames = Math.max(0, ...this.layout.tracks.map((part) => part.frames));
    this.duration = duration;
    this.picture = el('div', { class: 'picture' });
    this.status = el('div', { class: 'specstate', hidden: true });
    this.number = 0;
    this.width = 0;
    this.height = 0;
    this.controller = null;
    this.loading = null;
  }

  show(message, failed) {
    this.status.textContent = message;
    this.status.hidden = message === '';
    this.status.classList.toggle('err', !!failed);
  }

  tell(message, handed = []) {
    if (this.number) painter.worker.postMessage({ number: this.number, ...message }, handed);
  }

  open() {
    if (!this.layout.rate) {
      this.show('no spectrogram: the manifest has no sample rate; rebuild it with build_manifest.py', true);
      return;
    }
    if (!painter) startPainter(this.params);
    this.number = ++songs;
    painter.shows = this;
    painter.canvas.hidden = true;
    this.picture.replaceChildren(painter.canvas);
    this.tell({ kind: 'open', layout: this.layout });
    this.loading = this.load(this.number);
  }

  async load(number) {
    this.controller = new AbortController();
    this.show('loading the spectrogram…');
    const { src, bytes } = this.source;
    try {
      const response = await fetch(dataUrl(src), { cache: 'no-store', signal: this.controller.signal });
      if (!response.ok) throw new Error('GET ' + src + ' answered HTTP ' + response.status);
      const buffer = await response.arrayBuffer();
      if (number !== this.number) return;
      if (buffer.byteLength !== bytes) throw new Error(src + ' has ' + buffer.byteLength + ' bytes, the manifest says ' + bytes + '; rebuild it with build_manifest.py');
      this.tell({ kind: 'codes', buffer }, [buffer]);
      this.show('');
    } catch (error) {
      if (number === this.number) this.show('no spectrogram: ' + error.message, true);
    }
  }

  hear(index, sound, layer = 0) {
    const channels = Array.from({ length: sound.numberOfChannels }, (_, side) => sound.getChannelData(side).slice());
    this.tell({ kind: 'sound', index, layer, rate: sound.sampleRate, channels }, channels.map((channel) => channel.buffer));
  }

  level(index, levels) {
    this.tell({ kind: 'levels', index, levels });
  }

  close() {
    if (!this.number) return;
    this.controller.abort();
    this.tell({ kind: 'close' });
    this.number = 0;
    painter.shows = null;
    tellLate(false);
    this.show('');
  }

  measure(entry) {
    const box = entry.devicePixelContentBoxSize?.[0];
    const scale = window.devicePixelRatio || 1;
    this.width = box ? box.inlineSize : Math.round(entry.contentRect.width * scale);
    this.height = box ? box.blockSize : Math.round(entry.contentRect.height * scale);
  }

  paint(audible, { start, span, low, high, whole }) {
    if (!this.number || !this.frames || this.width < 1 || this.height < 1) return;
    this.tell({ kind: 'view', view: { audible, start, span, low, high, whole, width: this.width, height: this.height } });
  }
}
