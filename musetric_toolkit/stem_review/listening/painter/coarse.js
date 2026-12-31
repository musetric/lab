import { PALETTE } from './palette.js';

const COLOURS = new Uint32Array(PALETTE.buffer);

export class Coarse {
  constructor(params) {
    this.params = params;
    const { db_floor: floor, db_step: step, display_db: [low, high] } = params;
    this.colours = Uint32Array.from({ length: 256 }, (_, code) => {
      const level = code ? (10 * Math.log10(Math.fround(10 ** ((floor + code * step) / 10))) - low) * 255 / (high - low) : 0;
      return COLOURS[Math.min(255, Math.max(0, level)) | 0];
    });
  }

  bandsOf(view, height) {
    const { bands, low_hz: low, high_hz: high } = this.params;
    if (view.whole) return Int32Array.from({ length: bands }, (_, row) => bands - 1 - row);
    const [lowest, octaves] = [Math.log2(low), Math.log2(high / low)];
    return Int32Array.from({ length: height }, (_, row) => {
      const octave = view.high - (view.high - view.low) * (row + 0.5) / height;
      return Math.min(bands - 1, Math.max(0, Math.floor((octave - lowest) / octaves * bands)));
    });
  }

  image(view, codes) {
    const { bands, hop } = this.params;
    const { width } = view;
    const frames = codes.length / bands;
    const rows = this.bandsOf(view, view.height);
    const pixels = new Uint32Array(width * rows.length);
    const column = new Uint8Array(bands);
    const [begin, perColumn] = [view.start / hop, view.span / hop / width];
    for (let x = 0; x < width; x++) {
      let first = Math.ceil(begin + x * perColumn - 0.5);
      let last = Math.ceil(begin + (x + 1) * perColumn - 0.5);
      if (last <= first) {
        first = Math.round(begin + (x + 0.5) * perColumn - 0.5);
        last = first + 1;
      }
      column.fill(0);
      for (let frame = Math.max(0, first); frame < Math.min(frames, last); frame++) {
        const base = frame * bands;
        for (let band = 0; band < bands; band++) if (codes[base + band] > column[band]) column[band] = codes[base + band];
      }
      for (let row = 0; row < rows.length; row++) pixels[row * width + x] = this.colours[column[rows[row]]];
    }
    return { width, height: rows.length, pixels };
  }
}
