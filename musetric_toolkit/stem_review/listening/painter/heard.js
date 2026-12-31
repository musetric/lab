import { Coder } from './coder.js';

const SLICE_MS = 4;
const MOST_KNOWN_BYTES = 128 * 2 ** 20;
const UNTOUCHED = '1,0,0';

function nearest(count) {
  const turns = Array.from({ length: 2 ** count }, (_, number) => Array.from({ length: count }, (_, index) => (number >> index) % 2 === 1));
  const clicks = (turn) => turn.filter(Boolean).length;
  return turns.sort((one, other) => clicks(one) - clicks(other));
}

export class Heard {
  constructor(params, { tracks, sum, rate }, mix, { coderFor, ready, slow }) {
    this.params = params;
    this.layout = { tracks, sum, rate };
    this.frames = Math.max(0, ...tracks.map(({ frames }) => frames));
    this.turns = nearest(tracks.length).slice(0, Math.max(1, Math.floor(MOST_KNOWN_BYTES / (this.frames * params.bands))));
    this.all = tracks.map(() => true);
    this.mix = mix;
    this.coderFor = coderFor;
    this.ready = ready;
    this.slow = slow;
    this.failed = false;
    this.prepared = null;
    this.known = new Map();
    this.wanted = tracks.map(() => false);
    this.coder = null;
    this.busy = false;
    this.closed = false;
  }

  take(buffer) {
    const part = ({ offset, frames }) => new Uint8Array(buffer, offset, frames * this.params.bands);
    this.prepared = { tracks: this.layout.tracks.map(part), sum: this.layout.sum && part(this.layout.sum) };
  }

  name(audible) {
    return audible.map((on, index) => (on ? this.mix.tracks[index].levels.join() : '')).join(' ');
  }

  alreadyThere(audible) {
    const heard = audible.flatMap((on, index) => (on ? [index] : []));
    if (!heard.length) return new Uint8Array(0);
    if (!this.prepared || heard.some((index) => this.mix.tracks[index].levels.join() !== UNTOUCHED)) return null;
    if (heard.length === 1) return this.prepared.tracks[heard[0]];
    return heard.length === audible.length ? this.prepared.sum : null;
  }

  codes(audible) {
    return this.alreadyThere(audible) ?? this.known.get(this.name(audible)) ?? null;
  }

  plainCoder() {
    return new Coder(this.params, this.layout.rate, this.mix.rate);
  }

  want(audible) {
    this.wanted = audible;
    this.tellSlow();
    this.work();
  }

  tellSlow() {
    if (this.failed && !this.closed && !this.codes(this.wanted)) this.slow();
  }

  close() {
    this.closed = true;
  }

  next() {
    const { wanted, all, mix, turns } = this;
    if (this.closed || !mix.ready(wanted.some(Boolean) ? wanted : all)) return [];
    this.coder ??= this.coderFor(this.layout.rate, mix.rate) ?? this.plainCoder();
    const sets = (this.coder.manyAtOnce && mix.ready(all) ? turns : turns.slice(0, 1)).map((turn) => wanted.map((on, index) => on !== turn[index]));
    if (sets.slice(0, wanted.length + 1).every((audible) => this.codes(audible))) return [];
    return sets.filter((audible) => audible.some(Boolean) && !this.codes(audible));
  }

  async work() {
    if (this.busy) return;
    this.busy = true;
    for (let sets = this.next(); sets.length; sets = this.next()) await this.code(sets);
    this.busy = false;
  }

  givesWay(names) {
    return this.closed || (!names.includes(this.name(this.wanted)) && this.mix.ready(this.wanted) && !this.codes(this.wanted));
  }

  async code(sets) {
    const names = sets.map((audible) => this.name(audible));
    const encoding = this.coder.encode(this.mix.soundsOf(sets), this.frames);
    let step = { done: false };
    while (!step.done) {
      const priority = names.includes(this.name(this.wanted)) ? 'user-visible' : 'background';
      step = await scheduler.postTask(() => {
        if (this.givesWay(names)) return null;
        const until = performance.now() + SLICE_MS;
        let next = encoding.next();
        while (!next.done && performance.now() < until) next = encoding.next();
        return next;
      }, { priority });
      if (!step) {
        encoding.return();
        return;
      }
    }
    try {
      this.keep(names, await step.value);
    } catch (error) {
      console.warn('The card did not give the codes of the picture, they are counted without it: ' + error.message);
      this.coder = this.plainCoder();
      this.failed = true;
      this.tellSlow();
      return;
    }
    if (!this.closed && names.includes(this.name(this.wanted))) this.ready();
  }

  keep(names, coded) {
    names.forEach((name, index) => this.known.set(name, coded[index]));
    let bytes = [...this.known.values()].reduce((sum, { length }) => sum + length, 0);
    for (const [oldest, { length }] of this.known) {
      if (bytes <= MOST_KNOWN_BYTES || names.includes(oldest)) break;
      this.known.delete(oldest);
      bytes -= length;
    }
  }
}
