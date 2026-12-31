import { defaultSpectrogramSpectralBands } from 'product/spectrogram/defaultConfig.cross.ts';
import './worker.js';

const WINDOW_SAMPLES = 4096;

for (const band of defaultSpectrogramSpectralBands) band.windowSize = WINDOW_SAMPLES;
