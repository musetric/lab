import { Spectrogram as PlainSpectrogram } from './spectrogram-plain.js';

const FINE_SECONDS = 60;

export class Spectrogram extends PlainSpectrogram {
  paint(audible, { start, span, low, high, whole }) {
    super.paint(audible, { start, span, low, high, whole: whole && span > FINE_SECONDS });
  }
}
