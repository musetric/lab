import { flushDynamicParams } from 'product/spectrogram/common/dynamicUniform.ts';
import { createPlainSource } from 'product/spectrogram/common/source.ts';
import { createSpectrogramProcessorTimer } from 'product/spectrogram/common/processorTimer.ts';
import { mapTrackKeys } from 'product/spectrogram/config.cross.ts';
import { createSpectrogramConfigurator } from 'product/spectrogram/configurator.ts';
import { defaultSpectrogramConfig } from 'product/spectrogram/defaultConfig.cross.ts';
import { dispatchCompute } from 'product/spectrogram/processor/computeDispatch.ts';
import { commitResidentPlans, createConfigInvalidationScope, createRenderPlans, createTrackResidents, createTrackWork, writeTrackSamples } from 'product/spectrogram/processor/renderPlan.ts';
import { PALETTE } from './palette.js';
import { BANDS, SHADER, VIEW_BYTES } from './shader.js';

const STEP_SECONDS = 0.025;
const MOST_STEPS = 4;
const SIDES = ['lead', 'recording'];
const NO_MARKERS = { spectrum: {}, fundamental: undefined, remap: undefined };

export class Fine {
  constructor(device, params) {
    this.device = device;
    this.params = params;
    this.configurator = createSpectrogramConfigurator(device, createSpectrogramProcessorTimer(device).markers);
    this.configurator.updateConfig({
      ...defaultSpectrogramConfig,
      canvas: new OffscreenCanvas(1, 1),
      playheadRatio: 0,
      windowName: 'hann',
      minFrequency: params.low_hz,
      maxFrequency: params.high_hz
    });
    this.residents = createTrackResidents();
    this.config = undefined;
    this.group = null;
    const module = device.createShaderModule({ code: SHADER });
    this.pipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module, entryPoint: 'corner' },
      fragment: { module, entryPoint: 'colour', targets: [{ format: 'rgba8unorm' }] }
    });
    this.view = this.uniform(new ArrayBuffer(VIEW_BYTES));
    this.palette = this.uniform(Float32Array.from(PALETTE, (value) => value / 255).buffer);
    this.silence = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
  }

  rehearse() {
    const target = this.device.createTexture({ size: [64, 64], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT });
    const view = { start: 0, low: Math.log2(this.params.low_hz), high: Math.log2(this.params.high_hz), width: 64, height: 64 };
    const silence = createPlainSource(new Float32Array(48000));
    for (const span of [1, 3]) this.draw({ ...view, span }, [silence, silence], 48000, target);
    target.destroy();
  }

  uniform(bytes) {
    const buffer = this.device.createBuffer({ size: bytes.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(buffer, 0, bytes);
    return buffer;
  }

  configure(view, sides, rate) {
    const steps = Math.min(MOST_STEPS, Math.max(1, Math.ceil(view.span / view.width / STEP_SECONDS)));
    const columns = view.width * steps;
    this.configurator.updateConfig({
      sampleRate: rate,
      visibleTime: view.span * (columns - 1) / columns,
      zeroPaddingFactor: steps > 1 ? 1 : 2,
      viewSize: { width: columns, height: 1 },
      lanes: mapTrackKeys((key) => ({
        ...defaultSpectrogramConfig.lanes[key],
        showSpectrogram: SIDES.indexOf(key) < sides,
        showFundamental: false,
        sourceStretch: 1
      }))
    });
    return steps;
  }

  bind(runtime) {
    const levels = SIDES.flatMap((key) => runtime.tracks[key].lane.bandSpectra.map((spectrum) => spectrum.rawMagnitudeBuffer));
    const buffers = [this.view, this.palette, ...Array.from({ length: SIDES.length * BANDS }, (_, index) => levels[index] ?? this.silence)];
    if (this.group && buffers.every((buffer, index) => buffer === this.group.buffers[index])) return this.group.bound;
    const entries = buffers.map((buffer, binding) => ({ binding, resource: { buffer } }));
    this.group = { buffers, bound: this.device.createBindGroup({ layout: this.pipeline.getBindGroupLayout(0), entries }) };
    return this.group.bound;
  }

  tell(view, steps, runtime, plans, sides) {
    const bytes = new DataView(new ArrayBuffer(VIEW_BYTES));
    const floats = (at, values) => values.forEach((value, index) => bytes.setFloat32(at + index * 4, value, true));
    const whole = (at, values) => values.forEach((value, index) => bytes.setUint32(at + index * 4, value, true));
    const { sampleRate, windowCount, zeroPaddingFactor } = runtime.config;
    floats(0, [view.width, view.height, view.low, view.high]);
    whole(16, [steps, windowCount, sides, 0, ...SIDES.map((key) => plans[key].baseSlot)]);
    floats(40, this.params.display_db);
    runtime.tracks.lead.lane.bandSpectra.forEach(({ windowSize, band }, index) => {
      const amplitude = windowSize / zeroPaddingFactor / 4;
      floats(48 + index * 16, [windowSize / 2, sampleRate / windowSize, 1 / (sides * amplitude ** 2), 0]);
      const last = index === BANDS - 1;
      floats(48 + (BANDS + index) * 16, [index ? band.minFrequency : 0, index ? band.fullMinFrequency : 0, last ? sampleRate : band.fullMaxFrequency, last ? sampleRate : band.maxFrequency]);
    });
    this.device.queue.writeBuffer(this.view, 0, bytes.buffer);
  }

  draw(view, sources, rate, target) {
    const steps = this.configure(view, sources.length, rate);
    const samples = Object.fromEntries(sources.map((source, side) => [SIDES[side], source]));
    const runtime = this.configurator.configure();
    const changed = runtime.config !== this.config;
    const work = createTrackWork(runtime, samples);
    const trackProgress = view.start * rate / sources[0].songLength;
    const plans = createRenderPlans({
      columns: new Array(runtime.config.windowCount).fill(false),
      configInvalidationScope: changed ? createConfigInvalidationScope(this.config, runtime.config) : new Set(),
      remapInvalidated: false,
      invalidatedSamples: [],
      residents: this.residents,
      runtime, samples, trackProgress, work
    });
    writeTrackSamples({ runtime, samples, plans, work, trackProgress, recordedEnds: undefined });
    this.tell(view, steps, runtime, plans, sources.length);
    const encoder = this.device.createCommandEncoder();
    dispatchCompute(encoder, { ctx: { plans, runtime, work }, markers: NO_MARKERS });
    const pass = encoder.beginRenderPass({ colorAttachments: [{ view: target.createView(), loadOp: 'clear', storeOp: 'store' }] });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bind(runtime));
    pass.draw(3);
    pass.end();
    const command = encoder.finish();
    flushDynamicParams(this.device);
    this.device.queue.submit([command]);
    commitResidentPlans(this.residents, samples, plans, work);
    this.config = runtime.config;
  }
}
