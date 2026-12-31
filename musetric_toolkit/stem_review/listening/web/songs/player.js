import { loudOutput } from './loudness.js';
import { Player as SharedPlayer } from './player-plain.js';

const TURN_SECONDS = 0.004;
const LEAD_SECONDS = 0.01;
const NOISE = 'noise';

export class Player extends SharedPlayer {
  changed = () => {};

  addTrack(track) {
    super.addTrack(track);
    track.raise = 1;
    track.stem = track.kind === NOISE ? this.tracks.findLast((one) => one.kind !== NOISE) : track;
  }

  get stems() {
    return this.tracks.filter((track) => track.stem === track);
  }

  get noises() {
    return this.tracks.filter((track) => track.stem !== track);
  }

  get whole() {
    return this.stems.every((stem) => stem.on) && !this.tracks.some((track) => track.solo);
  }

  noisesAre(on) {
    return this.noises.every((noise) => noise.on === on && !noise.solo);
  }

  turnNoises(on) {
    for (const noise of this.noises) Object.assign(noise, { on, solo: false });
    this.applyMix();
  }

  flipNoises() {
    this.turnNoises(!this.noises.some((noise) => noise.audible));
  }

  clearSolo() {
    for (const track of this.tracks) track.solo = false;
    for (const stem of this.stems) stem.on = true;
    this.applyMix();
  }

  applyMix() {
    const anySolo = this.tracks.some((track) => track.solo);
    for (const track of this.tracks) track.audible = anySolo ? track.solo || (track.on && track.stem.solo) : track.on;
    this.raised = !this.stems.some((stem) => stem.audible);
    const turn = loudOutput().context.currentTime + LEAD_SECONDS;
    for (const track of this.tracks) {
      track.level = this.raised ? track.raise : 1;
      track.gain?.gain.setTargetAtTime(this.gainOf(track), turn, TURN_SECONDS);
      this.showLevel(track);
    }
    this.changed();
    this.paint();
  }

  gainOf(track) {
    return track.audible ? track.level : 0;
  }

  showLevel(track) {
    const level = track.audible ? track.level : track.raise;
    if (!this.opened || !track.buffer || track.pictured === level) return;
    track.pictured = level;
    this.spectrogram.level(this.tracks.indexOf(track), [level, 0, 0]);
  }

  open() {
    if (!this.opened) for (const track of this.tracks) track.pictured = 1;
    super.open();
  }

  async loadTrack(track, signal) {
    await super.loadTrack(track, signal);
    if (!signal.aborted) this.showLevel(track);
  }

  sound() {
    super.sound();
    for (const track of this.tracks) if (track.gain) track.gain.gain.value = this.gainOf(track);
  }
}
