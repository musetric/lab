import { Player as LayeredPlayer } from './player-layers.js';
import { startAt } from './time.js';

const REST = 'rest';
const WHOLE = 'whole';

export class Player extends LayeredPlayer {
  startsAt = 0;
  rest = null;

  takeLayers(parts, ways, opensWith) {
    super.takeLayers(parts, ways, opensWith);
    this.rest = this.tracks.find((track) => this.layerOf(track) === REST) ?? null;
  }

  shown() {
    return this.rest ? [...super.shown(), this.rest] : super.shown();
  }

  get allOn() {
    return super.shown().every((track) => track.audible);
  }

  clearSolo() {
    if (!this.rest) {
      super.clearSolo();
      return;
    }
    for (const track of this.tracks) Object.assign(track, { on: track !== this.rest || track.on, solo: false });
    this.applyMix();
  }

  paint() {
    if (!this.rest) {
      super.paint();
      return;
    }
    if (!this.opened || !this.spectrogram) return;
    const whole = this.allOn;
    this.spectrogram.paint(this.tracks.map((track) => (whole && track !== this.rest ? this.layerOf(track) === WHOLE : track.audible)), this.timeline.view);
  }

  open() {
    startAt(this.startsAt);
    super.open();
  }

  draw(time) {
    if (this.opened) startAt(this.startsAt);
    super.draw(time);
  }
}
