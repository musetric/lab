const PARTS = 4;

function turnsOf(length) {
  return Float64Array.from({ length: length / PARTS * 6 }, (_, index) => {
    const angle = -2 * Math.PI * Math.floor(index / 6) * (1 + (index % 6 >> 1)) / length;
    return index % 2 ? Math.sin(angle) : Math.cos(angle);
  });
}

function quarter(from, to, turns, count, stride) {
  const [real, imaginary] = from;
  const [realOut, imaginaryOut] = to;
  const apart = stride * count;
  for (let block = 0; block < count; block++) {
    const cos1 = turns[block * 6];
    const sin1 = turns[block * 6 + 1];
    const cos2 = turns[block * 6 + 2];
    const sin2 = turns[block * 6 + 3];
    const cos3 = turns[block * 6 + 4];
    const sin3 = turns[block * 6 + 5];
    for (let step = 0; step < stride; step++) {
      const a = block * stride + step;
      const b = a + apart;
      const c = b + apart;
      const d = c + apart;
      const sumRe = real[a] + real[c];
      const sumIm = imaginary[a] + imaginary[c];
      const lessRe = real[a] - real[c];
      const lessIm = imaginary[a] - imaginary[c];
      const otherRe = real[b] + real[d];
      const otherIm = imaginary[b] + imaginary[d];
      const turnedRe = imaginary[b] - imaginary[d];
      const turnedIm = real[d] - real[b];
      const first = PARTS * block * stride + step;
      const second = first + stride;
      const third = second + stride;
      const fourth = third + stride;
      const re1 = lessRe + turnedRe;
      const im1 = lessIm + turnedIm;
      const re2 = sumRe - otherRe;
      const im2 = sumIm - otherIm;
      const re3 = lessRe - turnedRe;
      const im3 = lessIm - turnedIm;
      realOut[first] = sumRe + otherRe;
      imaginaryOut[first] = sumIm + otherIm;
      realOut[second] = re1 * cos1 - im1 * sin1;
      imaginaryOut[second] = re1 * sin1 + im1 * cos1;
      realOut[third] = re2 * cos2 - im2 * sin2;
      imaginaryOut[third] = re2 * sin2 + im2 * cos2;
      realOut[fourth] = re3 * cos3 - im3 * sin3;
      imaginaryOut[fourth] = re3 * sin3 + im3 * cos3;
    }
  }
}

function halve(from, to, stride) {
  for (const side of [0, 1]) {
    for (let step = 0; step < stride; step++) {
      to[side][step] = from[side][step] + from[side][step + stride];
      to[side][step + stride] = from[side][step] - from[side][step + stride];
    }
  }
}

export class Fourier {
  constructor(size) {
    this.input = [new Float64Array(size), new Float64Array(size)];
    this.spare = [new Float64Array(size), new Float64Array(size)];
    this.passes = [];
    let length = size;
    for (; length >= PARTS; length /= PARTS) this.passes.push({ turns: turnsOf(length), count: length / PARTS, stride: size / length });
    this.odd = length === 2 ? size / 2 : 0;
  }

  run() {
    let [from, to] = [this.input, this.spare];
    for (const { turns, count, stride } of this.passes) {
      quarter(from, to, turns, count, stride);
      [from, to] = [to, from];
    }
    if (!this.odd) return from;
    halve(from, to, this.odd);
    return to;
  }
}
