import { el } from './dom.js';
import { clock } from './time.js';
import { warn } from './warning.js';

const ROUTE = 'data/clips/by-eye.json';
const FORMAT = 1;

export async function loadMarksByEye() {
  try {
    const response = await fetch(ROUTE, { cache: 'no-store' });
    if (response.status === 404) return {};
    const { format, items } = await response.json();
    if (format === FORMAT) return items;
    warn('No marks by eye, clips/by-eye.json is of the format ' + format + ', not ' + FORMAT);
  } catch (error) {
    warn('No marks by eye, clips/by-eye.json could not be read: ' + error.message);
  }
  return {};
}

function span(from, to) {
  return clock(from, true) + '–' + clock(to, true);
}

function row(mark, player) {
  const time = el('button', { type: 'button', class: 'at', title: 'Go to ' + clock(mark.from, true) }, [span(mark.from, mark.to)]);
  time.addEventListener('click', () => {
    time.blur();
    player.seek(mark.from);
  });
  return [
    time,
    el('div', { class: 'eye-track', title: mark.track, text: mark.track }),
    el('div', { class: 'eye-seen' }, [
      el('b', { text: mark.what }),
      el('span', { class: 'eye-how', text: ' · ' + [mark.pitch, mark.sure].filter(Boolean).join(' · ') }),
      el('div', { text: mark.seen })
    ]),
    el('div', { class: 'eye-yours', text: mark.owner ?? 'nothing yet' })
  ];
}

function line(mark, duration) {
  const bar = el('div', { class: 'by-eye' });
  bar.style.left = (mark.from / duration * 100) + '%';
  bar.style.width = ((mark.to - mark.from) / duration * 100) + '%';
  return bar;
}

export function marksTab(marks, player, duration) {
  if (!marks.length) return [];
  player.timeline.grid.append(...marks.map((mark) => line(mark, duration)));
  const content = el('div', { class: 'eyes' }, [
    el('span'), el('span'), el('span', { class: 'eye-head', text: 'Seen in the spectrogram, by Claude' }), el('span', { class: 'eye-head', text: 'You said' }),
    marks.map((mark) => row(mark, player))
  ]);
  return [{ name: 'By eye ' + marks.length, content, questions: [], aside: true }];
}

export function marksSign(marks) {
  return marks.length ? el('span', { class: 'eye-sign', title: 'marks by eye: ' + marks.length }) : null;
}
