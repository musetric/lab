import { dataUrl, el } from './dom.js';
import { Layers } from './layers.js';
import { loudOutput, wakeLoudness } from './loudness.js';
import { Loop, loopTime, playbackRange } from './loop.js';
import { Spectrogram } from './spectrogram.js';
import { clock, moment } from './time.js';
import { Timeline } from './timeline.js';
import { warn } from './warning.js';

const RETRY_MS = 300;
const END_CHECK_MS = 100;
const LEAD_SECONDS = 0.03;
const LAYER_LEAD_SECONDS = 0.06;
const FADE_SECONDS = 0.008;
const TURN_SECONDS = 0.004;
const END_MARGIN_SECONDS = 0.02;
const SEEK_END_MARGIN_SECONDS = 0.25;

const players = new Set();

function oneSided(buffer, context) {
  if (buffer.numberOfChannels !== 2) return buffer;
  const [left, right] = [buffer.getChannelData(0), buffer.getChannelData(1)];
  for (let index = 0; index < left.length; index++) if (left[index] !== right[index]) return buffer;
  const mono = context.createBuffer(1, buffer.length, buffer.sampleRate);
  mono.copyToChannel(left, 0);
  return mono;
}

export class Player {
  constructor(id, params) {
    this.id = id;
    this.params = params;
    this.tracks = [];
    this.joined = false;
    this.opened = false;
    this.position = 0;
    this.playing = false;
    this.token = 0;
    this.check = 0;
    this.raf = 0;
    this.paintFrame = 0;
    this.running = null;
    this.held = false;
    this.loading = null;
    this.abort = null;
    this.spectrogram = null;
    this.timeline = null;
    this.playButton = el('button', { type: 'button', class: 'play', 'aria-pressed': 'false', title: 'Play or pause (Space)', 'aria-label': 'Play or pause' });
    this.timeLabel = el('span', { class: 'time' });
    this.hoverLabel = el('span', { class: 'hover' });
    this.playButton.addEventListener('click', () => {
      this.playButton.blur();
      this.toggle();
    });
    this.render();
    players.add(this);
  }

  dur() {
    return this.tracks[0].duration;
  }

  time() {
    if (!this.running) return this.position;
    const { context } = loudOutput();
    const heard = context.currentTime - (context.outputLatency || 0) - this.running.at;
    return Math.min(this.dur(), loopTime(this.running.from + Math.max(0, heard), this.running.range));
  }

  reachable(time) {
    const range = this.loop?.range;
    if (range) return time < range.start || time >= range.end ? range.start : time;
    return Math.max(0, Math.min(this.dur() - Math.min(SEEK_END_MARGIN_SECONDS, this.dur() / 2), time));
  }

  addTrack(track) {
    track.url = dataUrl(track.src);
    track.layers = track.layerFiles ? new Layers(track.layerFiles, track.name, () => this.tickLayers(track)) : null;
    track.on = !track.off;
    track.solo = false;
    track.audible = true;
    track.buffer = null;
    track.gain = null;
    this.tracks.push(track);
  }

  async loadSound(url, signal, tries = 2) {
    try {
      const { context } = loudOutput();
      const response = await fetch(url, { cache: 'no-store', signal });
      if (!response.ok) throw new Error('HTTP ' + response.status);
      return oneSided(await context.decodeAudioData(await response.arrayBuffer()), context);
    } catch (error) {
      if (signal.aborted || tries === 1) throw error;
      await new Promise((resolve) => setTimeout(resolve, RETRY_MS));
      signal.throwIfAborted();
      return this.loadSound(url, signal, tries - 1);
    }
  }

  async loadTrack(track, signal) {
    try {
      const buffer = await this.loadSound(track.url, signal);
      if (signal.aborted) return;
      track.buffer = buffer;
      this.spectrogram.hear(this.tracks.indexOf(track), buffer);
    } catch (error) {
      if (signal.aborted) return;
      if (track.row) {
        track.row.classList.add('err');
        track.row.title = 'Could not open ' + track.src;
      }
      warn('Could not open ' + track.src + ' (' + error.message + '): is it in the data folder the server was started with?');
    }
  }

  async loadLayers(track, signal) {
    const { layers } = track;
    const [buffers] = await Promise.all([
      Promise.all(layers.sources.map((src) => src && this.loadSound(dataUrl(src), signal))),
      this.loading
    ]);
    signal.throwIfAborted();
    if (buffers.some((buffer) => buffer && buffer.length !== track.buffer?.length)) throw new Error('not as long as its track');
    layers.buffers = buffers;
    buffers.forEach((buffer, layer) => buffer && this.spectrogram.hear(this.tracks.indexOf(track), buffer, layer));
  }

  async tickLayers(track) {
    const { layers } = track;
    const { signal } = this.abort;
    layers.show(!layers.buffers.length);
    try {
      layers.loading ??= this.loadLayers(track, signal);
      await layers.loading;
    } catch (error) {
      if (signal.aborted || !layers.loading) return;
      layers.reset();
      warn('Could not take ' + track.src + ' apart (' + error.message + ')');
      return;
    }
    if (signal.aborted) return;
    layers.show(false);
    this.turnLayers(track);
    layers.levels = layers.asked;
    this.spectrogram.level(this.tracks.indexOf(track), layers.levels);
  }

  turnLayers(track) {
    if (!this.running) return;
    const { sampleRate, currentTime } = loudOutput().context;
    const { at, from, gains } = this.running;
    const frames = Math.ceil((currentTime + LAYER_LEAD_SECONDS - at) * sampleRate);
    const turn = at + frames / sampleRate;
    this.join(track, turn, (Math.round(from * sampleRate) + frames) / sampleRate);
    gains.get(track).forEach((gain, layer) => gain.setTargetAtTime(track.layers.asked[layer], turn, TURN_SECONDS));
  }

  view(source, duration) {
    this.spectrogram = new Spectrogram(this.params, source, this.tracks, duration);
    this.timeline = new Timeline(this, this.spectrogram, duration);
    this.loop = new Loop(this, source.rate ?? loudOutput().context.sampleRate);
    if (!this.spectrogram.frames) warn('No spectrogram data for ' + this.id + ': rebuild clips/manifest.json with build_manifest.py.');
    const { picture } = this.spectrogram;
    const resizer = new ResizeObserver((entries) => {
      this.spectrogram.measure(entries[entries.length - 1]);
      this.schedulePaint();
    });
    try {
      resizer.observe(picture, { box: 'device-pixel-content-box' });
    } catch {
      resizer.observe(picture);
    }
    return this.timeline.element;
  }

  open() {
    if (this.opened) return;
    this.opened = true;
    this.position = this.reachable(this.position);
    for (const track of this.tracks) if (track.row) track.row.classList.remove('err');
    this.abort = new AbortController();
    this.spectrogram.open();
    this.loading = Promise.all(this.tracks.map((track) => this.loadTrack(track, this.abort.signal)));
    this.draw(this.position);
    this.paint();
  }

  close() {
    if (!this.opened) return;
    if (this.playing) this.stop();
    this.position = this.position > this.reachable(this.position) ? 0 : this.position;
    this.opened = false;
    this.abort.abort();
    this.loading = null;
    for (const track of this.tracks) {
      track.buffer = null;
      track.layers?.reset();
    }
    this.spectrogram.close();
    this.timeline.showWhole();
  }

  paint() {
    if (!this.opened || !this.spectrogram) return;
    this.spectrogram.paint(this.tracks.map((track) => track.audible), this.timeline.view);
  }

  schedulePaint() {
    if (this.paintFrame) return;
    this.paintFrame = requestAnimationFrame(() => {
      this.paintFrame = 0;
      this.paint();
    });
  }

  showHover(place) {
    const time = this.timeline.moveCursor(place);
    this.hoverLabel.textContent = time === null ? '' : 'cursor ' + moment(time, this.dur(), this.timeline.digits);
  }

  draw(time) {
    const duration = this.dur();
    if (this.timeline?.show(time)) this.paint();
    this.timeLabel.textContent = clock(time, true) + ' / ' + clock(duration, true);
  }

  render() {
    this.playButton.setAttribute('aria-pressed', this.playing ? 'true' : 'false');
  }

  seek(time, exact = false) {
    const target = exact ? time : this.reachable(time);
    this.timeline?.jump(target);
    if (this.playing) {
      this.start(target, exact);
      return;
    }
    this.position = target;
    this.draw(target);
  }

  hold() {
    this.held = this.playing;
    if (this.playing) this.stop();
  }

  letGo() {
    if (this.held) this.start(this.position);
    this.held = false;
  }

  applyMix() {
    const anySolo = this.tracks.some((track) => track.solo);
    for (const track of this.tracks) {
      track.audible = anySolo ? track.solo : track.on;
      if (track.gain) track.gain.gain.setTargetAtTime(track.audible ? 1 : 0, loudOutput().context.currentTime, TURN_SECONDS);
      if (track.onButton) {
        track.onButton.setAttribute('aria-pressed', track.on ? 'true' : 'false');
        track.onButton.textContent = track.on ? 'on' : 'off';
        track.soloButton.setAttribute('aria-pressed', track.solo ? 'true' : 'false');
      }
      if (track.row) track.row.classList.toggle('off', !track.audible);
    }
    this.paint();
  }

  shown() {
    return this.joined ? this.tracks.filter((track) => !track.joins) : this.tracks;
  }

  group(track) {
    return this.joined ? this.tracks.filter((one) => one === track || one.joins === track.key) : [track];
  }

  joinVoices(joined) {
    this.joined = joined;
    for (const track of this.shown()) {
      const group = this.group(track);
      const [on, solo] = [group.some((one) => one.on), group.some((one) => one.solo)];
      for (const one of group) Object.assign(one, { on, solo });
    }
    this.applyMix();
  }

  flip(track, what) {
    const value = !track[what];
    for (const one of this.group(track)) one[what] = value;
    this.applyMix();
  }

  toggleSolo(index) {
    const track = this.shown()[index];
    if (track?.soloButton) this.flip(track, 'solo');
  }

  toggleOn(index) {
    const track = this.shown()[index];
    if (track?.onButton) this.flip(track, 'on');
  }

  clearSolo() {
    for (const track of this.tracks) track.solo = false;
    this.applyMix();
  }

  toggle() {
    if (this.playing) this.stop();
    else this.start();
  }

  async start(from, exact = false) {
    if (!this.opened) return;
    for (const other of players) if (other !== this && other.playing) other.stop();
    const token = ++this.token;
    const before = this.time();
    this.silence();
    const asked = from === undefined && before > this.reachable(before) ? 0 : from ?? before;
    this.position = exact ? asked : this.reachable(asked);
    this.playing = true;
    this.render();
    this.draw(this.position);
    await Promise.all([wakeLoudness(), this.loading]);
    if (token === this.token) this.sound();
  }

  sound() {
    const { context, input } = loudOutput();
    const fade = context.createGain();
    fade.connect(input);
    const at = context.currentTime + LEAD_SECONDS;
    fade.gain.setValueAtTime(0, at);
    fade.gain.linearRampToValueAtTime(1, at + FADE_SECONDS);
    this.running = { range: playbackRange(this.loop?.range, context.sampleRate), from: this.position, at, sources: [], fade, gains: new Map() };
    for (const track of this.tracks) {
      if (!track.buffer) continue;
      track.gain = context.createGain();
      track.gain.gain.value = track.audible ? 1 : 0;
      track.gain.connect(fade);
      this.running.gains.set(track, []);
      this.join(track, at, this.position);
    }
    if (!this.running.range) this.check = setInterval(() => {
      if (this.time() >= this.dur() - END_MARGIN_SECONDS) this.onEnd();
    }, END_CHECK_MS);
    this.tick();
  }

  join(track, at, from) {
    const { context } = loudOutput();
    const { sources, gains } = this.running;
    const joined = gains.get(track);
    const buffers = [track.buffer, ...(track.layers?.buffers.slice(1) ?? [])];
    buffers.forEach((buffer, layer) => {
      if (!buffer || joined[layer]) return;
      const gain = context.createGain();
      gain.gain.value = track.layers ? track.layers.levels[layer] : 1;
      gain.connect(track.gain);
      const source = context.createBufferSource();
      source.buffer = buffer;
      source.connect(gain);
      const { range } = this.running;
      if (range) {
        source.loop = true;
        source.loopStart = range.start;
        source.loopEnd = range.end;
      }
      source.start(at, loopTime(from, range));
      sources.push(source);
      joined[layer] = gain.gain;
    });
  }

  silence() {
    clearInterval(this.check);
    if (!this.running) return;
    const { sources, fade } = this.running;
    this.position = this.time();
    this.running = null;
    const now = loudOutput().context.currentTime;
    fade.gain.cancelScheduledValues(now);
    fade.gain.setTargetAtTime(0, now, TURN_SECONDS);
    for (const source of sources) source.stop(now + 10 * TURN_SECONDS);
    sources[0]?.addEventListener('ended', () => fade.disconnect());
    for (const track of this.tracks) track.gain = null;
  }

  tick() {
    cancelAnimationFrame(this.raf);
    const step = () => {
      if (!this.playing) return;
      this.draw(this.time());
      this.raf = requestAnimationFrame(step);
    };
    this.raf = requestAnimationFrame(step);
  }

  onEnd() {
    if (!this.playing) return;
    this.stop();
    this.position = this.dur();
    this.draw(this.position);
  }

  stop() {
    this.token++;
    this.playing = false;
    this.silence();
    cancelAnimationFrame(this.raf);
    this.render();
    this.draw(this.time());
  }
}
