const HOP = 32;
const AHEAD_HOPS = 16;
const HOLD_SECONDS = 0.03;
const SINGING_DB = -30;
const RISE_DB_PER_SECOND = 120;
const NOTHING = 1e-9;

const ratio = (db) => 10 ** (db / 20);

class LiftQuiet extends AudioWorkletProcessor {
  static get parameterDescriptors() {
    return [{ name: 'lift', defaultValue: 0, minValue: 0, maxValue: 48, automationRate: 'k-rate' }];
  }

  constructor() {
    super();
    this.late = [0, 1].map(() => new Float32Array(HOP * AHEAD_HOPS));
    this.peaks = new Float32Array(AHEAD_HOPS + Math.ceil((HOLD_SECONDS * sampleRate) / HOP));
    this.steps = new Float32Array(AHEAD_HOPS);
    this.rise = (RISE_DB_PER_SECOND * HOP) / sampleRate;
    this.hop = 0;
    this.step = 0;
    this.gain = 1;
  }

  lifted(peak, lift) {
    this.peaks[this.hop % this.peaks.length] = peak;
    const level = 20 * Math.log10(Math.max(NOTHING, ...this.peaks));
    this.step = Math.min(lift, Math.max(0, SINGING_DB - level), this.step + this.rise);
    this.steps[this.hop % AHEAD_HOPS] = this.step;
    return ratio(this.steps.reduce((sum, step) => sum + step, 0) / AHEAD_HOPS);
  }

  process([input], [output], { lift }) {
    for (let from = 0; from < output[0].length; from += HOP) {
      let peak = 0;
      for (const channel of input) for (let at = from; at < from + HOP; at++) peak = Math.max(peak, Math.abs(channel[at]));
      const before = this.gain;
      this.gain = this.lifted(peak, lift[0]);
      const place = (this.hop % AHEAD_HOPS) * HOP;
      output.forEach((channel, side) => {
        const late = this.late[side];
        for (let at = 0; at < HOP; at++) {
          channel[from + at] = late[place + at] * (before + ((this.gain - before) * (at + 1)) / HOP);
          late[place + at] = input[side] ? input[side][from + at] : 0;
        }
      });
      this.hop++;
    }
    return true;
  }
}

registerProcessor('lift-quiet', LiftQuiet);
