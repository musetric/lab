import { Player as SharedPlayer } from './player-plain.js';
import { Player as ReviewPlayer } from './player-review.js';

export class Player extends ReviewPlayer {
  mix = false;

  start(from, exact = false) {
    if (from === undefined && !this.loop.range && this.position < this.dur()) return super.start(this.position, true);
    return super.start(from, exact);
  }

  flip(track, what) {
    if (this.mix && what) SharedPlayer.prototype.flip.call(this, track, what);
    else super.flip(track, what);
  }

  clearSolo() {
    if (this.mix) SharedPlayer.prototype.clearSolo.call(this);
    else super.clearSolo();
  }

  isolate(key) {
    const track = this.tracks.find((one) => one.key === key);
    if (this.layered) {
      const part = this.layered.get(track);
      if (part.layer === 'whole') this.clearSolo();
      else {
        this.way = part.way;
        for (const one of this.tracks) Object.assign(one, { on: this.layerOf(one) === part.layer, solo: false });
        this.applyMix();
      }
    } else if (this.mix) {
      for (const one of this.tracks) one.solo = one === track;
      this.applyMix();
    } else this.flip(track);
  }
}
