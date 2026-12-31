const WINDOW_SECONDS = 0.093;
const SHAPE = 9;

const BROWSERS = { taps: 32, cutoff: 0.9, steps: 64 };

export const TAPS = 32;

export const sizeOf = (rate) => 1 << Math.round(Math.log2(WINDOW_SECONDS * rate));

export const taperOf = (size) => Float64Array.from({ length: size }, (_, index) => 0.5 - 0.5 * Math.cos(2 * Math.PI * index / size));

export function spansOf({ bands, low_hz: low, high_hz: high }, rate, size) {
  const step = rate / size;
  const edge = (band) => low * (high / low) ** (band / bands);
  return Array.from({ length: bands }, (_, band) => {
    const centre = Math.sqrt(edge(band) * edge(band + 1));
    if (centre >= rate / 2) return { first: 0, count: 0, share: 0 };
    const first = Math.ceil(edge(band) / step);
    const count = Math.min(size / 2 + 1, Math.ceil(edge(band + 1) / step)) - first;
    if (count >= 2) return { first, count, share: 0 };
    const lower = Math.floor(centre / step);
    return { first: lower, count: 1, share: centre / step - lower };
  });
}

const common = (one, other) => (other ? common(other, one % other) : one);

function bessel(x) {
  let [sum, term] = [1, 1];
  for (let step = 1; term > sum * 1e-12; step++) {
    term *= (x / 2 / step) ** 2;
    sum += term;
  }
  return sum;
}

function tap(at) {
  const inside = 1 - (at / (TAPS / 2)) ** 2;
  if (inside <= 0) return 0;
  const wave = at ? Math.sin(Math.PI * at) / (Math.PI * at) : 1;
  return wave * bessel(SHAPE * Math.sqrt(inside)) / bessel(SHAPE);
}

export function backTo(rate, heard) {
  const [up, down] = [heard, rate].map((one) => one / common(rate, heard));
  const taps = Float32Array.from({ length: down * TAPS }, (_, index) => tap(Math.floor(index / TAPS) / down - (index % TAPS - TAPS / 2 + 1)));
  return { up, down, taps, whole: (sample) => Math.floor(sample * up / down) - TAPS / 2 + 1, phase: (sample) => ((sample * up) % down + down) % down };
}

export function lostInBrowser(rate, heard, size) {
  const { taps, cutoff, steps } = BROWSERS;
  if (rate === heard) return new Float32Array(size / 2 + 1).fill(1);
  const edge = cutoff * Math.min(1, heard / rate);
  const kernel = Float64Array.from({ length: taps / 2 * steps + 1 }, (_, index) => {
    const at = index / steps;
    const turn = 2 * Math.PI * index / (taps * steps);
    const wave = at ? Math.sin(Math.PI * at * edge) / (Math.PI * at) : edge;
    return (index ? 2 : 1) / steps * wave * (0.42 + 0.5 * Math.cos(turn) + 0.08 * Math.cos(2 * turn));
  });
  return Float32Array.from({ length: size / 2 + 1 }, (_, bin) => kernel.reduce((sum, part, index) => sum + part * Math.cos(2 * Math.PI * bin / size * index / steps), 0) ** 2);
}
