import { Spectrogram as SongSpectrogram } from './spectrogram-plain.js';

export class Spectrogram extends SongSpectrogram {
  paint(audible, { start, span, low, high }) {
    super.paint(audible, { start, span, low, high, whole: false });
  }
}
