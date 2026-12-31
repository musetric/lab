import { loudOutput } from './loudness.js';
import { Player as VersionPlayer } from './player-before.js';
import { Player as SharedPlayer } from './player-plain.js';

const TURN_SECONDS = 0.004;
const LEAD_SECONDS = 0.01;
const WHOLE = 'whole';

export class Player extends VersionPlayer {
  layered = null;

  takeLayers(parts, ways, opensWith) {
    this.layered = new Map(this.tracks.map((track) => [track, parts.find((part) => part.file === track.key)]));
    this.main = parts.find((part) => part.layer !== WHOLE).layer;
    this.way = ways - 1;
    this.changed = () => {};
    for (const track of this.tracks) Object.assign(track, { on: !opensWith || this.layerOf(track) === opensWith, solo: false });
  }

  layerOf(track) {
    return this.layered.get(track).layer;
  }

  shown() {
    return this.layered ? this.tracks.filter((track) => this.layered.get(track).way === this.way) : super.shown();
  }

  group(track) {
    return this.layered ? this.tracks.filter((one) => this.layerOf(one) === this.layerOf(track)) : super.group(track);
  }

  get allOn() {
    return this.shown().every((track) => track.audible);
  }

  turnTo(way) {
    this.way = way;
    this.applyMix();
  }

  flip(track, what) {
    if (this.layered) SharedPlayer.prototype.flip.call(this, track, what);
    else super.flip(track);
  }

  clearSolo() {
    if (!this.layered) {
      super.clearSolo();
      return;
    }
    for (const track of this.tracks) Object.assign(track, { on: true, solo: false });
    this.applyMix();
  }

  applyMix() {
    if (!this.layered) {
      super.applyMix();
      return;
    }
    const shown = this.shown();
    const anySolo = shown.some((track) => track.solo);
    for (const track of this.tracks) track.audible = shown.includes(track) && (anySolo ? track.solo : track.on);
    const turn = loudOutput().context.currentTime + LEAD_SECONDS;
    const mainHeard = shown.some((track) => track.audible && this.layerOf(track) === this.main);
    for (const track of this.tracks) {
      track.level = mainHeard ? 1 : 10 ** ((this.layered.get(track).raise_db ?? 0) / 20);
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
    if (!this.opened || !track.buffer || track.pictured === track.level) return;
    track.pictured = track.level;
    this.spectrogram.level(this.tracks.indexOf(track), [track.level, 0, 0]);
  }

  open() {
    if (!this.opened) for (const track of this.tracks) track.pictured = 1;
    super.open();
  }

  async loadTrack(track, signal) {
    await super.loadTrack(track, signal);
    if (this.layered && !signal.aborted) this.showLevel(track);
  }

  sound() {
    super.sound();
    if (!this.layered) return;
    for (const track of this.tracks) if (track.gain) track.gain.gain.value = this.gainOf(track);
  }

  paint() {
    if (!this.layered) {
      super.paint();
      return;
    }
    if (!this.opened || !this.spectrogram) return;
    const whole = this.allOn;
    this.spectrogram.paint(this.tracks.map((track) => (whole ? this.layerOf(track) === WHOLE : track.audible)), this.timeline.view);
  }
}
