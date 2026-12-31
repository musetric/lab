import { createPlainSource } from 'product/spectrogram/common/source.ts';
import { added } from './added.js';

const UNTOUCHED = [1, 0, 0];

function together(sounds, length) {
  if (sounds.length === 1 && sounds[0].level === 1) return createPlainSource(sounds[0].samples);
  return {
    ...createPlainSource(new Float32Array(0)),
    songLength: length,
    length,
    forEachRun: (from, count, run) => run(added(sounds, from, count), 0, 0, count)
  };
}

export class Mix {
  constructor(count) {
    this.tracks = Array.from({ length: count }, () => ({ layers: [], levels: UNTOUCHED }));
    this.rate = 0;
    this.heard = '';
    this.sources = [];
  }

  take(index, layer, rate, channels) {
    this.tracks[index].layers[layer] = channels;
    this.rate = rate;
    this.heard = '';
  }

  level(index, levels) {
    this.tracks[index].levels = levels;
    this.heard = '';
  }

  ready(audible) {
    return audible.some(Boolean) && audible.every((on, index) => !on || this.tracks[index].layers[0]);
  }

  sidesOf(indices) {
    const known = this.tracks.map(({ layers }) => layers[0]).filter(Boolean);
    const playing = indices.flatMap((index) => {
      const { layers, levels } = this.tracks[index];
      return layers.map((channels, layer) => ({ channels, level: levels[layer] })).filter(({ level }) => level !== 0);
    });
    const sides = Math.max(...[...known, ...playing.map(({ channels }) => channels)].map((channels) => channels.length));
    return Array.from({ length: sides }, (_, side) => playing.map(({ channels, level }) => ({ samples: channels[side] ?? channels[0], level })));
  }

  soundsOf(audibles) {
    const layers = this.tracks.flatMap((track, index) => track.layers.map((channels, layer) => ({ channels, index, layer })).filter(Boolean));
    const levels = audibles.map((audible) => layers.map(({ index, layer }) => (audible[index] ? this.tracks[index].levels[layer] : 0)));
    const played = layers.map((_, at) => levels.some((set) => set[at] !== 0));
    const heard = (list) => list.filter((_, at) => played[at]);
    return { sounds: heard(layers).map(({ channels }) => channels), sets: levels.map(heard) };
  }

  of(audible) {
    const known = this.tracks.map(({ layers }) => layers[0]).filter(Boolean);
    const heard = [audible.map(Number).join(''), known.length].join(' ');
    if (heard === this.heard) return this.sources;
    this.heard = heard;
    const length = Math.max(...known.map((channels) => channels[0].length));
    this.sources = this.sidesOf(audible.flatMap((on, index) => (on ? [index] : []))).map((sounds) => together(sounds, length));
    return this.sources;
  }
}
