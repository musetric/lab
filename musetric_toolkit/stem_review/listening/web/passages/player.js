import { Player as SongPlayer } from './player-songs.js';

export class Player extends SongPlayer {
  addTrack(track) {
    super.addTrack(track);
    track.stem = track;
  }

  get stems() {
    return this.tracks.slice(0, 1);
  }

  get noises() {
    return this.tracks.slice(1);
  }

  get whole() {
    return this.tracks.every((track) => track.audible);
  }

  noisesAre(on) {
    return this.stems.every((voice) => voice.audible) && this.noises.every((layer) => layer.audible === on);
  }

  turnNoises(on) {
    for (const voice of this.stems) Object.assign(voice, { on: true, solo: false });
    super.turnNoises(on);
  }

  clearSolo() {
    this.turnNoises(true);
  }
}
