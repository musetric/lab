import { el } from './dom.js';
import { clockTo, isLong } from './time.js';
import { View } from './view.js';

const TICK_STEPS = [5, 10, 15, 30, 60, 120, 300];
const CLOSE_TICK_STEPS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, ...TICK_STEPS];
const MAX_TICKS = 20;
const SCRUB_MS = 90;
const FREQUENCIES = [50, 100, 200, 500, 1000, 2000, 5000, 10000];
const CLOSE_FREQUENCIES = [[1, 1.5, 2, 3, 4, 5, 7], [1, 1.2, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 9]].map((list) => (
  [10, 100, 1000, 10000].flatMap((power) => list.map((value) => value * power))));
const LEAST_LABEL_GAP = 0.075;
const DRAG_PIXELS = 4;
const WHEEL_LINE_PIXELS = 16;
const WHEEL_PAGE_PIXELS = 400;
const ZOOM_SENSITIVITY = 0.002;
const TO_REST_MS = 120;
const LONGEST_FRAME_MS = 50;
const STILL = 0.00001;

function ticks(view) {
  const { start, span, duration } = view;
  const steps = view.wholeTime ? TICK_STEPS : CLOSE_TICK_STEPS;
  const step = steps.find((candidate) => span / candidate <= MAX_TICKS) || steps[steps.length - 1];
  const first = view.wholeTime ? 0 : Math.max(0, Math.floor(start / step));
  const last = Math.min(Math.floor((duration + 0.001) / step), Math.ceil((start + span) / step));
  return { step, first, last };
}

function frequencies(view) {
  if (view.wholePitch) return FREQUENCIES;
  const place = (hz) => (Math.log2(hz) - view.low) / (view.high - view.low);
  const shown = [FREQUENCIES, ...CLOSE_FREQUENCIES].map((list) => list.filter((hz) => place(hz) > 0.03 && place(hz) < 0.97));
  const roomy = shown.filter((list) => list.every((hz, index) => index === 0 || place(hz) - place(list[index - 1]) >= LEAST_LABEL_GAP));
  return roomy[roomy.length - 1] ?? shown[0];
}

function named(hz, index) {
  const name = hz < 1000 ? String(Math.round(hz)) : (Math.round(hz / 100) / 10) + 'k';
  return index === 0 && hz < 1000 ? name + ' Hz' : name;
}

function wheelDelta(event) {
  const sideways = event.shiftKey && Math.abs(event.deltaX) > Math.abs(event.deltaY);
  const delta = sideways ? event.deltaX : event.deltaY;
  return delta * [1, WHEEL_LINE_PIXELS, WHEEL_PAGE_PIXELS][event.deltaMode];
}

const asksToZoom = (event) => event.shiftKey || event.ctrlKey || event.metaKey;

export class Timeline {
  constructor(player, spectrogram, duration) {
    this.player = player;
    this.view = new View(duration, spectrogram.params.low_hz, spectrogram.params.high_hz);
    this.version = 0;
    this.time = 0;
    this.hover = null;
    this.drag = null;
    this.settling = false;
    this.shownAt = 0;
    this.frame = 0;
    this.lastScrub = 0;
    this.drawn = {};
    this.playhead = el('div', { class: 'ph' });
    this.cursor = el('div', { class: 'hv', hidden: true });
    this.grid = el('div', { class: 'grid' });
    this.marks = el('div', { class: 'marks' });
    this.pitches = el('div', { class: 'freqs' });
    this.box = el('div', {
      class: spectrogram.frames ? 'spec' : 'spec nodata',
      role: 'img',
      'aria-label': 'Spectrogram of what is audible now'
    }, [spectrogram.picture, this.grid, this.pitches, spectrogram.status, this.playhead, this.cursor]);
    this.ruler = el('div', { class: 'ruler', title: (isLong(duration) ? 'Minutes and seconds' : 'Seconds') + '; click: go there' }, [this.marks]);
    this.bind(this.box);
    this.bind(this.ruler);
    this.element = el('div', { class: 'specwrap' }, [this.box, this.ruler]);
    this.show(0);
  }

  get digits() {
    return this.view.span > 20 ? 1 : 2;
  }

  get held() {
    return this.drag !== null && this.drag.kind !== 'zoom';
  }

  placeOf(event) {
    const rect = this.box.getBoundingClientRect();
    return Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
  }

  heightOf(event) {
    const rect = this.box.getBoundingClientRect();
    return Math.min(1, Math.max(0, (rect.bottom - event.clientY) / rect.height));
  }

  bind(area) {
    const { player, view } = this;
    const at = (event) => view.timeAt(this.placeOf(event));
    area.addEventListener('wheel', (event) => this.wheel(event), { passive: false });
    area.addEventListener('pointerdown', (event) => {
      if (event.button > 0) return;
      area.setPointerCapture(event.pointerId);
      const waits = area === this.box && (!view.whole || asksToZoom(event));
      this.drag = { kind: waits ? 'press' : 'scrub', x: event.clientX, y: event.clientY, zooms: asksToZoom(event), height: this.heightOf(event) };
      if (waits) return;
      this.lastScrub = performance.now();
      player.seek(at(event));
    });
    area.addEventListener('pointermove', (event) => {
      if (this.drag && area.hasPointerCapture(event.pointerId)) this.dragged(event, at);
      player.showHover(this.placeOf(event));
    });
    area.addEventListener('pointerup', (event) => {
      if (!area.hasPointerCapture(event.pointerId)) return;
      const { kind, zooms } = this.drag;
      this.drag = null;
      area.releasePointerCapture(event.pointerId);
      if (kind === 'scrub' || (kind === 'press' && !zooms)) player.seek(at(event));
      if (kind === 'move') player.letGo();
    });
    area.addEventListener('pointercancel', () => {
      if (this.drag?.kind === 'move') player.letGo();
      this.drag = null;
    });
    area.addEventListener('pointerleave', () => player.showHover(null));
  }

  jump(time) {
    this.settling = false;
    this.view.jump(time);
  }

  zoomTime(scale) {
    this.settling = true;
    this.view.zoomTime(scale);
  }

  leadLine(time) {
    const now = performance.now();
    const passed = Math.min(LONGEST_FRAME_MS, now - this.shownAt);
    this.shownAt = now;
    if (this.held || !(this.player.playing || this.settling)) return;
    if (!this.settling && this.view.stand(time)) return;
    this.view.goToRest(1 - Math.exp(-passed / TO_REST_MS));
  }

  settle(before) {
    if (!this.settling || this.frame) return;
    if (!this.held && Math.abs(this.view.line - before) < STILL) {
      this.settling = false;
      return;
    }
    this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      this.player.draw(this.player.time());
    });
  }

  wheel(event) {
    if (!asksToZoom(event)) return;
    event.preventDefault();
    const scale = Math.exp(-wheelDelta(event) * ZOOM_SENSITIVITY);
    if (event.shiftKey) this.zoomTime(scale);
    else this.view.zoomPitch(this.heightOf(event), scale);
    this.changed();
    this.player.showHover(this.placeOf(event));
  }

  dragged(event, at) {
    const { drag, view, player } = this;
    if (drag.kind === 'press') {
      const [right, down] = [Math.abs(event.clientX - drag.x), Math.abs(event.clientY - drag.y)];
      if (Math.max(right, down) < DRAG_PIXELS) return;
      drag.across = down > right;
      if (drag.zooms) drag.kind = 'zoom';
      else if (drag.across) drag.kind = 'pitch';
      else drag.kind = view.wholeTime ? 'scrub' : 'move';
      if (drag.kind === 'move') {
        player.hold();
        drag.line = view.line;
      }
    }
    const rect = this.box.getBoundingClientRect();
    const [right, down] = [event.clientX - drag.x, event.clientY - drag.y];
    if (drag.kind === 'scrub') {
      this.scrub(at(event));
      return;
    }
    [drag.x, drag.y] = [event.clientX, event.clientY];
    if (drag.kind === 'move') {
      view.moveTo(view.start - right / rect.width * view.span);
      player.seek(view.timeAt(drag.line));
    }
    if (drag.kind === 'pitch') view.movePitch(down / rect.height);
    if (drag.kind === 'zoom' && drag.across) view.zoomPitch(drag.height, Math.exp(-down * ZOOM_SENSITIVITY));
    if (drag.kind === 'zoom' && !drag.across) this.zoomTime(Math.exp(right * ZOOM_SENSITIVITY));
    this.changed();
  }

  scrub(time) {
    const now = performance.now();
    if (now - this.lastScrub > SCRUB_MS) {
      this.lastScrub = now;
      this.player.seek(time);
    } else {
      this.jump(time);
      this.player.draw(time);
    }
  }

  showWhole() {
    if (this.view.whole) return;
    this.view.reset();
    this.changed();
  }

  changed() {
    if (this.show(this.time)) this.player.schedulePaint();
  }

  show(time) {
    const { view } = this;
    this.time = time;
    const before = view.line;
    this.leadLine(time);
    view.follow(time);
    this.settle(before);
    const moved = view.version !== this.version;
    this.version = view.version;
    if (moved) this.layOut();
    this.playhead.style.left = (view.line * 100) + '%';
    return moved;
  }

  layOut() {
    const { view } = this;
    this.box.classList.toggle('close', !view.whole);
    for (const layer of [this.grid, this.marks]) {
      layer.style.left = (-view.start / view.span * 100) + '%';
      layer.style.width = (view.duration / view.span * 100) + '%';
    }
    const { step, first, last } = ticks(view);
    const inTime = [step, first, last].join(' ');
    if (this.drawn.time !== inTime) this.drawTimes(step, first, last);
    const inPitch = [view.low, view.high].join(' ');
    if (this.drawn.pitch !== inPitch) this.drawPitches();
    this.drawn = { time: inTime, pitch: inPitch };
    if (this.hover !== null) this.player.showHover(this.hover);
  }

  drawTimes(step, first, last) {
    const { duration, wholeTime } = this.view;
    const digits = step >= 1 ? 0 : step >= 0.1 ? 1 : 2;
    const seconds = Array.from({ length: last - first + 1 }, (_, index) => (first + index) * step);
    const at = (mark, second) => {
      mark.style.left = (second / duration * 100) + '%';
      return mark;
    };
    this.marks.replaceChildren(...seconds.map((second, index) => {
      const mark = at(el('span', { text: isLong(duration) ? clockTo(second, digits) : second.toFixed(digits) }), second);
      if (second === 0) mark.className = 'first';
      else if (wholeTime && index === seconds.length - 1) mark.className = 'last';
      return mark;
    }));
    for (const line of this.grid.querySelectorAll('span')) line.remove();
    this.grid.prepend(...seconds.filter((second) => second > 0 && second < duration).map((second) => at(el('span'), second)));
  }

  drawPitches() {
    const { low, high } = this.view;
    this.pitches.replaceChildren(...frequencies(this.view).map((hz, index) => {
      const mark = el('span', { text: named(hz, index) });
      mark.style.top = ((1 - (Math.log2(hz) - low) / (high - low)) * 100) + '%';
      return mark;
    }));
  }

  moveCursor(place) {
    this.hover = place;
    this.cursor.hidden = place === null;
    if (place === null) return null;
    this.cursor.style.left = (place * 100) + '%';
    return this.view.timeAt(place);
  }
}
