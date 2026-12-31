const SHORTEST_SECONDS = 0.1;
const FEWEST_OCTAVES = 1;
const NEARLY_WHOLE = 0.999;
const REST = 0.4;
const AT_REST = 0.0005;

const within = (value, least, most) => Math.min(most, Math.max(least, value));

export class View {
  constructor(duration, lowHz, highHz) {
    this.duration = duration;
    this.lowest = Math.log2(lowHz);
    this.highest = Math.log2(highHz);
    this.version = 0;
    this.reset();
  }

  reset() {
    this.start = 0;
    this.span = this.duration;
    this.low = this.lowest;
    this.high = this.highest;
    this.line = 0;
    this.version++;
  }

  get wholeTime() {
    return this.span >= this.duration;
  }

  get wholePitch() {
    return this.high - this.low >= this.highest - this.lowest;
  }

  get whole() {
    return this.wholeTime && this.wholePitch;
  }

  place(time) {
    return (time - this.start) / this.span;
  }

  timeAt(place) {
    return this.start + place * this.span;
  }

  moveTo(start) {
    const next = within(start, 0, this.duration - this.span);
    if (next === this.start) return;
    this.start = next;
    this.version++;
  }

  jump(time) {
    const place = this.place(time);
    this.line = place >= 0 && place <= 1 ? place : REST;
  }

  stand(time) {
    if (this.line >= REST) return false;
    this.line = within(this.place(time), 0, REST);
    return true;
  }

  goToRest(share) {
    this.line += (REST - this.line) * share;
    if (share > 0 && Math.abs(REST - this.line) < AT_REST) this.line = REST;
  }

  follow(time) {
    if (this.place(time) === this.line) return;
    this.moveTo(time - this.line * this.span);
    this.line = within(this.place(time), 0, 1);
  }

  zoomTime(scale) {
    const span = Math.max(this.span / scale, Math.min(SHORTEST_SECONDS, this.duration));
    this.span = span > this.duration * NEARLY_WHOLE ? this.duration : span;
    this.version++;
  }

  zoomPitch(height, scale) {
    const size = this.high - this.low;
    const next = within(size / scale, FEWEST_OCTAVES, this.highest - this.lowest);
    this.pitchFrom(this.low + height * (size - next), next);
  }

  movePitch(heights) {
    const size = this.high - this.low;
    this.pitchFrom(this.low + heights * size, size);
  }

  pitchFrom(low, size) {
    this.low = within(low, this.lowest, this.highest - size);
    this.high = size >= this.highest - this.lowest ? this.highest : this.low + size;
    this.version++;
  }
}
