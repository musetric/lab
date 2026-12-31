import { Player as SharedPlayer } from './player-plain.js';

export class Player extends SharedPlayer {
  flip(track) {
    for (const one of this.tracks) one.on = one === track;
    this.applyMix();
  }

  clearSolo() {
    this.flip(this.tracks[0]);
  }
}
