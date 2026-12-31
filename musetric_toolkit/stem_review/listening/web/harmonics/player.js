import { Player as SongPlayer } from './player-songs.js';

const WHOLE = 'whole';
const OVERTONES = 'overtones';
const BETWEEN = 'between';
const END_SECONDS = 0.02;

let loops = true;

export class Player extends SongPlayer {
  addTrack(track) {
    super.addTrack(track);
    track.stem = track;
  }

  get stems() {
    return this.tracks.filter((track) => track.key !== BETWEEN);
  }

  get noises() {
    return this.tracks.filter((track) => track.key === BETWEEN);
  }

  get loops() {
    return loops;
  }

  turnLoop() {
    loops = !loops;
    this.changed();
  }

  onlyHeard(key) {
    return this.tracks.every((track) => track.audible === (track.key === key));
  }

  get whole() {
    return this.onlyHeard(WHOLE);
  }

  noisesAre(on) {
    return this.onlyHeard(on ? WHOLE : OVERTONES);
  }

  turnNoises(on) {
    for (const track of this.tracks) Object.assign(track, { on: track.key === (on ? WHOLE : OVERTONES), solo: false });
    this.applyMix();
  }

  flipNoises() {
    this.turnNoises(!this.whole);
  }

  clearSolo() {
    this.turnNoises(true);
  }

  flip(track, what) {
    const twice = (other) => (other.key === WHOLE) !== (track.key === WHOLE);
    if (!track[what]) for (const other of this.tracks.filter(twice)) other[what] = false;
    super.flip(track, what);
  }

  draw(time) {
    super.draw(time);
    if (loops && this.running && time >= this.dur() - END_SECONDS) this.onEnd();
  }

  onEnd() {
    if (loops && this.playing) this.start(0);
    else super.onEnd();
  }
}
