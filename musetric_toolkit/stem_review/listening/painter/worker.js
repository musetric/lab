import { getGpuDevice } from 'product/spectrogram/common/gpuDevice.ts';
import { CardCoder } from './card-coder.js';
import { Coarse } from './coarse.js';
import { Fine } from './fine.js';
import { Heard } from './heard.js';
import { Mix } from './mix.js';

const FRAMES_IN_FLIGHT = 2;
const EASY_SECONDS = 30;
const REST_MS = 120;

class Flat {
  constructor(canvas) {
    this.canvas = canvas;
    this.context = canvas.getContext('2d');
  }

  show({ width, height, pixels }) {
    Object.assign(this.canvas, { width, height });
    this.context.putImageData(new ImageData(new Uint8ClampedArray(pixels.buffer), width, height), 0, 0);
  }

  coder() {
    return null;
  }

  rest() {}

  async settle() {}
}

class Card {
  constructor(canvas, device, params) {
    this.canvas = canvas;
    this.device = device;
    this.params = params;
    this.context = canvas.getContext('webgpu');
    this.context.configure({ device, format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_DST });
    this.fine = new Fine(device, params);
    this.fine.rehearse();
    this.coders = new Map();
    this.flying = [];
  }

  coder(...rates) {
    const name = rates.join();
    if (!this.coders.has(name)) this.coders.set(name, new CardCoder(this.device, this.params, ...rates));
    return this.coders.get(name);
  }

  target(width, height) {
    if (this.canvas.width !== width) this.canvas.width = width;
    if (this.canvas.height !== height) this.canvas.height = height;
    return this.context.getCurrentTexture();
  }

  show({ width, height, pixels }) {
    this.device.queue.writeTexture({ texture: this.target(width, height) }, pixels, { bytesPerRow: width * 4 }, { width, height });
  }

  draw(view, mix) {
    this.fine.draw(view, mix.of(view.audible), mix.rate, this.target(view.width, view.height));
  }

  rest() {
    this.coders.forEach((coder) => coder.rest());
  }

  async settle() {
    this.flying.push(this.device.queue.onSubmittedWorkDone());
    while (this.flying.length > FRAMES_IN_FLIGHT) await this.flying.shift();
  }
}

async function screenFor(canvas, params) {
  try {
    return new Card(canvas, await getGpuDevice(), params);
  } catch (error) {
    postMessage({ kind: 'trouble', message: error.message });
    return new Flat(canvas);
  }
}

let params = null;
let screen = null;
let song = null;
let wanted = null;
let painting = false;
let resting = 0;

function waits(view) {
  if (view.span <= EASY_SECONDS || view.span === song.shown) return false;
  if (view.span !== song.asked) {
    song.asked = view.span;
    song.due = performance.now() + REST_MS;
    clearTimeout(resting);
    resting = setTimeout(() => again(song.view), REST_MS + 1);
  }
  return performance.now() < song.due;
}

function paint(view) {
  const { coarse, heard, mix } = song;
  const codes = heard.codes(view.audible);
  const fine = !view.whole && screen instanceof Card && mix.ready(view.audible) && (!waits(view) || !codes);
  if (fine) screen.draw(view, mix);
  else if (heard.prepared && codes) screen.show(coarse.image(view, codes));
  else return;
  song.shown = fine ? view.span : 0;
  if (view.whole) song.asked = 0;
  postMessage({ kind: 'drawn', song: song.number });
}

async function work() {
  if (painting) return;
  painting = true;
  await screen;
  while (wanted && song) {
    const view = wanted;
    wanted = null;
    paint(view);
    await screen.settle();
  }
  painting = false;
}

function again(view) {
  wanted = view;
  song.view = view;
  if (screen) song.heard.want(view.audible);
  work();
}

function openSong(number, layout) {
  const mix = new Mix(layout.tracks.length);
  const heard = new Heard(params, layout, mix, { coderFor: (...rates) => screen.coder(...rates), ready: () => again(song.view), slow: () => postMessage({ kind: 'slow', song: number }) });
  return { number, coarse: new Coarse(params), mix, heard, view: null, shown: 0, asked: 0, due: 0 };
}

const handlers = {
  async start({ canvas, spectrogram }) {
    params = spectrogram;
    painting = true;
    screen = await screenFor(canvas, params);
    painting = false;
    if (song?.view) again(song.view);
  },
  open({ number, layout }) {
    clearTimeout(resting);
    song?.heard.close();
    song = openSong(number, layout);
    wanted = null;
  },
  close() {
    clearTimeout(resting);
    song?.heard.close();
    song = null;
    wanted = null;
    screen?.rest();
  },
  codes({ number, buffer }) {
    if (song?.number !== number) return;
    song.heard.take(buffer);
    if (song.view) again(song.view);
  },
  sound({ number, index, layer, rate, channels }) {
    if (song?.number !== number) return;
    song.mix.take(index, layer, rate, channels);
    if (song.view) again(song.view);
  },
  levels({ number, index, levels }) {
    if (song?.number !== number) return;
    song.mix.level(index, levels);
    if (song.view) again(song.view);
  },
  view({ number, view }) {
    if (song?.number === number) again(view);
  }
};

self.addEventListener('message', ({ data }) => handlers[data.kind](data));
