import { el } from './dom.js';
import { clockTo } from './time.js';

const MIN_SECONDS = 0.01;
const DEFAULT_SECONDS = 4;

export function loopTime(seconds, range) {
  if (!range || seconds < range.end) return seconds;
  return range.start + (seconds - range.end) % (range.end - range.start);
}

export function playbackRange(range, sampleRate) {
  if (!range) return null;
  const snap = (seconds) => Math.round(seconds * sampleRate) / sampleRate;
  return { start: snap(range.start), end: snap(range.end) };
}

export class Loop {
  constructor(player, rate) {
    this.player = player;
    this.rate = rate;
    this.range = null;
    this.minimum = Math.min(player.dur(), Math.ceil(rate * MIN_SECONDS) / rate);
    this.button = el('button', { type: 'button', class: 'tg loop', text: 'Loop', 'aria-pressed': 'false', title: 'Repeat a range. Drag the two handles on the spectrogram.' });
    this.button.addEventListener('click', () => {
      this.button.blur();
      this.toggle();
    });
    this.label = el('div', { class: 'loop-label' });
    this.band = el('div', { class: 'loop-band', hidden: true }, [this.handle('start'), this.handle('end')]);
    player.timeline.grid.append(this.band);
    player.timeline.box.append(this.label);
    this.label.hidden = true;
  }

  toggle() {
    if (this.range) {
      this.change(null);
      return;
    }
    const { view } = this.player.timeline;
    const span = Math.min(DEFAULT_SECONDS, view.span);
    const start = Math.max(view.start, Math.min(this.player.time(), view.start + view.span - span));
    this.change(this.previous ?? { start, end: start + span });
  }

  change(range) {
    const player = this.player;
    const time = player.time();
    if (range) {
      if (range.start < 0 || range.end > player.dur() + 1 / this.rate || range.end - range.start < this.minimum - 1e-9) return;
      this.previous = playbackRange(range, this.rate);
    }
    this.range = range ? this.previous : null;
    this.draw();
    player.timeline.box.setAttribute('role', range ? 'group' : 'img');
    player.seek(this.range?.start ?? time, !range);
  }

  draw() {
    const { range, player } = this;
    this.button.setAttribute('aria-pressed', String(!!range));
    this.band.hidden = this.label.hidden = !range;
    if (!range) return;
    const { start, end } = range;
    const stamp = (t) => clockTo(t, 3);
    this.band.style.left = start / player.dur() * 100 + '%';
    this.band.style.width = (end - start) / player.dur() * 100 + '%';
    this.label.textContent = stamp(start) + ' – ' + stamp(end) + '  /  ' + (end - start).toFixed(3) + ' s';
    for (const handle of this.band.children) {
      const edge = handle.dataset.edge;
      const offset = player.startsAt ?? 0;
      handle.setAttribute('aria-valuemin', offset + (edge === 'start' ? 0 : start + this.minimum));
      handle.setAttribute('aria-valuemax', offset + (edge === 'end' ? player.dur() : end - this.minimum));
      handle.setAttribute('aria-valuenow', offset + range[edge]);
      handle.setAttribute('aria-valuetext', stamp(range[edge]));
    }
  }

  handle(edge) {
    const { player } = this;
    const timeline = player.timeline;
    const handle = el('div', { class: 'loop-handle', 'data-edge': edge, role: 'slider', tabindex: '0', 'aria-label': 'Loop ' + edge, title: 'Drag ' + edge + ' or use arrows. Shift moves by 0.1 s.' });
    const move = (time) => {
      const { start, end } = this.range;
      const at = edge === 'start' ? Math.max(0, Math.min(end - this.minimum, time)) : Math.min(player.dur(), Math.max(start + this.minimum, time));
      this.range = { start, end, [edge]: Math.round(at * this.rate) / this.rate };
      this.draw();
    };
    let drag = null;
    handle.addEventListener('pointerdown', (event) => {
      event.stopPropagation();
      if (event.button !== 0 || drag || !event.isPrimary) return;
      event.preventDefault();
      handle.focus({ preventScroll: true });
      handle.setPointerCapture(event.pointerId);
      player.hold();
      timeline.settling = false;
      drag = { id: event.pointerId, x: event.clientX, original: this.range, scale: timeline.view.span / timeline.box.getBoundingClientRect().width };
    });
    handle.addEventListener('pointermove', (event) => {
      event.stopPropagation();
      if (drag?.id === event.pointerId) move(drag.original[edge] + (event.clientX - drag.x) * drag.scale);
    });
    const finish = (event) => {
      event.stopPropagation();
      if (drag?.id !== event.pointerId) return;
      const range = event.type === 'pointercancel' ? drag.original : this.range;
      drag = null;
      if (!player.opened || !range) return;
      this.change(range);
      player.letGo();
    };
    for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) handle.addEventListener(type, finish);
    handle.addEventListener('keydown', (event) => {
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
      event.stopPropagation();
      event.preventDefault();
      const step = event.shiftKey ? 0.1 : 0.01;
      move(event.key === 'Home' ? 0 : event.key === 'End' ? player.dur() : this.range[edge] + (event.key === 'ArrowLeft' ? -step : step));
      this.change(this.range);
    });
    return handle;
  }
}
