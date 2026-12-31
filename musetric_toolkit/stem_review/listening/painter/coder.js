import { added } from './added.js';
import { Fourier } from './fourier.js';
import { TAPS, backTo, lostInBrowser, sizeOf, spansOf, taperOf } from './grid.js';

const FRAMES_PER_BLOCK = 32;
const MOST_CODE = 255;

export class Coder {
  manyAtOnce = false;

  constructor(params, rate, heard) {
    this.params = params;
    this.back = backTo(rate, heard);
    this.size = sizeOf(rate);
    this.hop = params.hop * rate;
    this.taper = taperOf(this.size);
    this.fullScale = (this.size / 4) ** 2;
    this.lost = lostInBrowser(rate, heard, this.size);
    this.spans = spansOf(params, rate, this.size);
    this.fourier = new Fourier(this.size);
    this.power = new Float64Array(this.size / 2 + 1);
  }

  * encode({ sounds, sets }, frames) {
    const sides = Math.max(...sounds.map(({ length }) => length));
    const coded = [];
    for (const levels of sets) {
      const playing = Array.from({ length: sides }, (_, side) => sounds.map((channels, sound) => ({ samples: channels[side] ?? channels[0], level: levels[sound] })).filter(({ level }) => level !== 0));
      coded.push(yield* this.encodeOne(playing, frames));
    }
    return coded;
  }

  * encodeOne(sides, frames) {
    const { hop, size, params: { bands } } = this;
    const codes = new Uint8Array(frames * bands);
    const from = (frame) => Math.round((frame + 0.5) * hop) - size / 2;
    for (let start = 0; start < frames; start += FRAMES_PER_BLOCK) {
      const end = Math.min(frames, start + FRAMES_PER_BLOCK);
      const samples = sides.map((sounds) => this.brought(sounds, from(start), from(end - 1) + size - from(start)));
      for (let frame = start; frame < end; frame++) {
        this.measure(samples, from(frame) - from(start));
        this.write(codes, frame * bands);
      }
      yield null;
    }
    return codes;
  }

  brought(sounds, from, count) {
    const { up, down, taps, whole, phase } = this.back;
    const heard = added(sounds, whole(from), Math.ceil(count * up / down) + TAPS + 1);
    return Float64Array.from({ length: count }, (_, index) => {
      const total = phase(from) + index * up;
      const [at, first] = [Math.floor(total / down), (total % down) * TAPS];
      let sum = 0;
      for (let tap = 0; tap < TAPS; tap++) sum += heard[at + tap] * taps[first + tap];
      return sum;
    });
  }

  measure(samples, from) {
    const { size, taper, fourier, power, fullScale, lost } = this;
    fourier.input.forEach((input, side) => {
      const heard = samples[side] ?? samples[0];
      for (let index = 0; index < size; index++) input[index] = heard[from + index] * taper[index];
    });
    const [real, imaginary] = fourier.run();
    for (let bin = 0; bin < power.length; bin++) {
      const mirror = (size - bin) % size;
      power[bin] = (real[bin] ** 2 + imaginary[bin] ** 2 + real[mirror] ** 2 + imaginary[mirror] ** 2) / 4 / fullScale / lost[bin];
    }
  }

  write(codes, at) {
    const { power, spans, params: { db_floor: floor, db_step: step } } = this;
    spans.forEach(({ first, count, share }, band) => {
      let sum = 0;
      for (let bin = first; bin < first + count; bin++) sum += power[bin];
      const level = count > 1 ? sum / count : sum * (1 - share) + (share ? power[first + 1] * share : 0);
      codes[at + band] = Math.min(MOST_CODE, Math.max(0, Math.round((10 * Math.log10(level) - floor) / step)));
    });
  }
}
