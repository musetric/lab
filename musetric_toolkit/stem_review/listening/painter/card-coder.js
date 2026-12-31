import { createFourierCell } from 'product/fft/index.ts';
import { TAPS, backTo, lostInBrowser, sizeOf, spansOf, taperOf } from './grid.js';

const FRAMES = 256;
const CODES_IN_WORD = 4;
const BYTES = 4;

const SLICE = `
struct Slice { size: u32, stride: u32, rows: u32, room: u32, up: u32, down: u32 };
@group(0) @binding(0) var<uniform> slice: Slice;
@group(0) @binding(1) var<storage, read> samples: array<f32>;
@group(0) @binding(2) var<storage, read> starts: array<vec2u>;
@group(0) @binding(3) var<storage, read> taper: array<f32>;
@group(0) @binding(4) var<storage, read> taps: array<f32>;
@group(0) @binding(5) var<storage, read_write> signal: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= slice.stride || id.y >= slice.rows) { return; }
  let at = id.y * slice.stride + id.x;
  if (id.x >= slice.size) { signal[at] = 0.0; return; }
  let start = starts[id.y % ${FRAMES}u];
  let total = start.y + id.x * slice.up;
  let here = id.y / ${FRAMES}u * slice.room + start.x + total / slice.down;
  let first = total % slice.down * ${TAPS}u;
  var sum = 0.0;
  for (var tap = 0u; tap < ${TAPS}u; tap += 1u) { sum += samples[here + tap] * taps[first + tap]; }
  signal[at] = sum * taper[id.x];
}`;

const CODE = `
struct Code { stride: u32, sounds: u32, sides: u32, bands: u32, sets: u32, base: u32, frames: u32, all: u32, scale: f32, floor: f32, step: f32 };
struct Span { first: u32, count: u32, share: f32 };
@group(0) @binding(0) var<uniform> code: Code;
@group(0) @binding(1) var<storage, read> signal: array<vec2f>;
@group(0) @binding(2) var<storage, read> spans: array<Span>;
@group(0) @binding(3) var<storage, read> levels: array<f32>;
@group(0) @binding(4) var<storage, read> lost: array<f32>;
@group(0) @binding(5) var<storage, read_write> words: array<u32>;

fn power(mixture: u32, frame: u32, bin: u32) -> f32 {
  var sum = 0.0;
  for (var side = 0u; side < code.sides; side += 1u) {
    var together = vec2f(0.0);
    for (var sound = 0u; sound < code.sounds; sound += 1u) {
      let level = levels[mixture * code.sounds + sound];
      if (level != 0.0) { together += level * signal[((sound * code.sides + side) * ${FRAMES}u + frame) * code.stride + bin]; }
    }
    sum += dot(together, together);
  }
  return sum / lost[bin];
}

fn coded(mixture: u32, frame: u32, band: u32) -> u32 {
  let span = spans[band];
  if (span.count == 0u) { return 0u; }
  var sum = 0.0;
  if (span.count > 1u) {
    for (var bin = 0u; bin < span.count; bin += 1u) { sum += power(mixture, frame, span.first + bin); }
    sum /= f32(span.count);
  } else {
    sum = power(mixture, frame, span.first) * (1.0 - span.share);
    if (span.share > 0.0) { sum += power(mixture, frame, span.first + 1u) * span.share; }
  }
  if (sum <= 0.0) { return 0u; }
  return u32(clamp(floor((10.0 * log2(sum * code.scale) / log2(10.0) - code.floor) / code.step + 0.5), 0.0, 255.0));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let across = code.bands / ${CODES_IN_WORD}u;
  if (id.x >= across || id.y >= code.frames) { return; }
  var word = 0u;
  for (var index = 0u; index < ${CODES_IN_WORD}u; index += 1u) { word |= coded(id.z, id.y, id.x * ${CODES_IN_WORD}u + index) << (index * 8u); }
  words[(id.z * code.all + code.base + id.y) * across + id.x] = word;
}`;

function packed(kinds, rows) {
  const bytes = new DataView(new ArrayBuffer(rows.length * kinds.length * BYTES));
  rows.forEach((row, index) => row.forEach((value, column) => {
    const at = (index * kinds.length + column) * BYTES;
    if (kinds[column] === 'u') bytes.setUint32(at, value, true);
    else bytes.setFloat32(at, value, true);
  }));
  return new Uint8Array(bytes.buffer);
}

export class CardCoder {
  manyAtOnce = true;

  constructor(device, params, rate, heard) {
    this.device = device;
    this.params = params;
    this.size = sizeOf(rate);
    this.stride = this.size + 2;
    this.hop = params.hop * rate;
    this.fullScale = (this.size / 4) ** 2;
    this.back = backTo(rate, heard);
    this.room = Math.ceil((FRAMES * this.hop + this.size) * heard / rate) + TAPS + 2;
    this.fourier = createFourierCell(device);
    this.starts = this.buffer(FRAMES * 2 * BYTES);
    this.taps = this.filled(this.back.taps);
    this.taper = this.filled(Float32Array.from(taperOf(this.size)));
    this.lost = this.filled(lostInBrowser(rate, heard, this.size));
    this.spans = this.filled(packed('uuf', spansOf(params, rate, this.size).map(({ first, count, share }) => [first, count, share])));
    [this.slicing, this.coding] = [SLICE, CODE].map((code) => device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } }));
    this.rows = 0;
  }

  buffer(size, usage = GPUBufferUsage.STORAGE) {
    return this.device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST });
  }

  filled(values, usage) {
    const buffer = this.buffer(values.byteLength, usage);
    this.device.queue.writeBuffer(buffer, 0, values);
    return buffer;
  }

  bound(pipeline, buffers) {
    return this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });
  }

  makeRoom(rows) {
    if (rows === this.rows) return;
    this.rest();
    this.rows = rows;
    this.samples = this.buffer(rows * this.room * BYTES);
    this.signal = this.buffer(rows * FRAMES * this.stride * BYTES);
    this.slice = this.filled(Uint32Array.of(this.size, this.stride, rows * FRAMES, this.room, this.back.up, this.back.down, 0, 0), GPUBufferUsage.UNIFORM);
    this.sliced = this.bound(this.slicing, [this.slice, this.samples, this.starts, this.taper, this.taps, this.signal]);
  }

  rest() {
    if (this.rows) [this.samples, this.signal, this.slice].forEach((buffer) => buffer.destroy());
    this.rows = 0;
  }

  load(waves, base) {
    const { device: { queue }, room, samples, back: { whole, phase } } = this;
    const from = (frame) => Math.round((frame + 0.5) * this.hop) - this.size / 2;
    const begin = whole(from(base));
    if (begin < 0 || waves.some((wave) => begin + room > wave.length)) this.submit((encoder) => encoder.clearBuffer(samples));
    waves.forEach((wave, row) => {
      const [first, last] = [Math.max(0, begin), Math.min(wave.length, begin + room)];
      if (last > first) queue.writeBuffer(samples, (row * room + first - begin) * BYTES, wave, first, last - first);
    });
    queue.writeBuffer(this.starts, 0, Uint32Array.from(Array.from({ length: FRAMES }, (_, frame) => from(base + frame)).flatMap((sample) => [whole(sample) - begin, phase(sample)])));
  }

  submit(tell) {
    const encoder = this.device.createCommandEncoder();
    tell(encoder);
    this.device.queue.submit([encoder.finish()]);
  }

  * encode({ sounds, sets }, frames) {
    const { device, params: { bands, db_floor: floor, db_step: step } } = this;
    const sides = Math.max(...sounds.map(({ length }) => length));
    const waves = sounds.flatMap((channels) => Array.from({ length: sides }, (_, side) => channels[side] ?? channels[0]));
    this.makeRoom(waves.length);
    const fourier = this.fourier.get({ signal: this.signal, config: { fourierMode: 'fftPackedStockhamR2c', zeroPaddingFactor: 1, windowSize: this.size, windowCount: waves.length * FRAMES } });
    const words = device.createBuffer({ size: sets.length * frames * bands, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const levels = this.filled(Float32Array.from(sets.flat()));
    const told = this.buffer(48, GPUBufferUsage.UNIFORM);
    const coded = this.bound(this.coding, [told, this.signal, this.spans, levels, this.lost, words]);
    let whole = false;
    try {
      for (let base = 0; base < frames; base += FRAMES) {
        const count = Math.min(FRAMES, frames - base);
        this.load(waves, base);
        device.queue.writeBuffer(told, 0, packed('uuuuuuuufff', [[this.stride / 2, sounds.length, sides, bands, sets.length, base, count, frames, 1 / sides / this.fullScale, floor, step]]));
        this.submit((encoder) => {
          const pass = encoder.beginComputePass();
          pass.setPipeline(this.slicing);
          pass.setBindGroup(0, this.sliced);
          pass.dispatchWorkgroups(Math.ceil(this.stride / 64), waves.length * FRAMES);
          fourier.dispatch(pass);
          pass.setPipeline(this.coding);
          pass.setBindGroup(0, coded);
          pass.dispatchWorkgroups(Math.ceil(bands / CODES_IN_WORD / 8), Math.ceil(count / 8), sets.length);
          pass.end();
        });
        yield null;
      }
      whole = true;
      return this.read(words, sets.length, frames * bands);
    } finally {
      [levels, told, ...(whole ? [] : [words])].forEach((buffer) => buffer.destroy());
    }
  }

  async read(words, count, bytes) {
    const { device } = this;
    const read = device.createBuffer({ size: count * bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.submit((encoder) => encoder.copyBufferToBuffer(words, 0, read, 0, count * bytes));
    await read.mapAsync(GPUMapMode.READ);
    const mapped = read.getMappedRange();
    const codes = Array.from({ length: count }, (_, set) => new Uint8Array(mapped.slice(set * bytes, (set + 1) * bytes)));
    [words, read].forEach((buffer) => buffer.destroy());
    return codes;
  }
}
