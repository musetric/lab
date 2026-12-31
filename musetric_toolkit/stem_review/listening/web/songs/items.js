import { el } from './dom.js';
import { renderItem as renderPlain } from './items-plain.js';

const HINTS = [[' solo', ' only this layer'], [' on/off', ' layer on, off'], [' clear solo', ' the whole song'], [' item', ' song']];

const MOST_LINES = 1.4;
const RECORDED = 'recorded';

let told = false;

export function labelOf(item) {
  return el('span', { class: 'song-title', text: item.title.replace(/[“”]/g, '') });
}

function button(name, text, title, onClick) {
  const made = el('button', { type: 'button', class: name, title }, [text]);
  made.addEventListener('click', () => {
    made.blur();
    onClick();
  });
  return made;
}

function pressed(made, on) {
  made.setAttribute('aria-pressed', on ? 'true' : 'false');
}

function tellOnce(about) {
  if (told) return;
  told = true;
  document.getElementById('nav').after(el('div', { class: 'about' }, about.map((text) => el('p', { text }))));
}

function heads(player, kinds, raisedDb) {
  const whole = button('tg', 'the whole song', 'All tracks together, without solo (0)', () => player.clearSolo());
  const ways = [['without the noise', false], ['with the noise', true]].map(([text, on]) => [button('tg', text, 'All noises on or off (V)', () => player.turnNoises(on)), on]);
  const louder = el('span', { class: 'louder', text: 'when only the noise is on, it is louder by ' + raisedDb + ' dB', hidden: !raisedDb });
  const element = [
    el('div', { class: 'over' }, [el('span', { class: 'tnum', text: '0' }), whole, el('span', { class: 'asked', text: kinds.voice.question })]),
    el('div', { class: 'over noises' }, [ways.map(([made]) => made), el('span', { class: 'asked', text: kinds.noise.question }), louder])
  ];
  const show = () => {
    pressed(whole, player.whole);
    for (const [made, on] of ways) pressed(made, player.noisesAre(on));
    louder.classList.toggle('now', player.raised);
  };
  return { element, show };
}

function showLayer(track, number) {
  track.onButton.title = 'Layer on or off (Shift+' + number + ')';
  track.soloButton.title = (track.stem === track ? 'Only this track, with its noise when that is on (' : 'Only this noise (') + number + ')';
  track.onButton.textContent = track.on ? 'layer on' : 'layer off';
  track.soloButton.textContent = 'alone';
  pressed(track.onButton, track.on);
  pressed(track.soloButton, track.solo);
  track.row.classList.toggle('off', !track.audible);
}

function hints(view) {
  const keys = view.querySelector('.keys');
  for (const [known, text] of HINTS) {
    const found = [...keys.children].find((span) => span.lastChild.data === known);
    if (found) found.lastChild.data = text;
  }
  keys.prepend(el('span', null, [el('kbd', { text: 'V' }), ' noise on, off']));
}

function saidLastTime(item, part, questions) {
  if (!item.earlier) return null;
  const name = part ? 'set' + item.earlier + '.' + part.file : item.earlier + '.song';
  const words = (part ? ['.0', '.1'] : ['.0']).map((end) => questions.answers.text(name + end)).filter(Boolean);
  if (!words.length && !part?.same) return null;
  const known = !part?.same ? 'last time:' : words.length ? 'not changed, last time:' : 'not changed since last time';
  const line = el('p', null, [el('span', { text: known }), words.map((text, index) => [index ? '. ' : ' ', el('span', { class: 'said', text })])]);
  const box = el('div', { class: 'last-time' }, [line, button('all', 'show all', null, () => {
    box.classList.toggle('open');
    fold(box);
  })]);
  return box;
}

function fold(box) {
  const line = box.firstChild;
  const open = box.classList.contains('open');
  box.lastChild.hidden = !open && line.scrollHeight - line.clientHeight <= 1;
  box.lastChild.textContent = open ? 'show less' : 'show all';
}

function widen(rows) {
  for (const row of rows.querySelectorAll('.trow')) {
    row.classList.remove('wide');
    const line = row.querySelector('.tg').offsetHeight;
    row.classList.toggle('wide', [...row.querySelectorAll('.pick, .grow')].some((field) => field.offsetHeight > MOST_LINES * line));
  }
}

function countTheSong(item, questions) {
  const parts = questions.ofItem(item.id).flatMap((question) => question.parts).map((part) => ({ ...part, optional: true }));
  questions.add({ qid: item.id, item: item.id, n: 'song', text: 'anything said', optional: false, parts, number: el('span') });
}

export function renderItem(item, round, questions) {
  const built = renderPlain(item, round, questions);
  const { view, player } = built;
  player.tracks.forEach((track, index) => {
    track.raise = 10 ** ((item.parts[index].raise_db ?? 0) / 20);
  });
  view.classList.add('song');
  tellOnce(round.meta.about);
  countTheSong(item, questions);
  hints(view);
  const { element, show } = heads(player, round.meta.part_kinds, item.raised_db);
  const rows = view.querySelector('.tracks');
  rows.prepend(...element);
  rows.addEventListener('input', () => requestAnimationFrame(() => widen(rows)));
  rows.querySelectorAll('.trow').forEach((row, index) => {
    const part = item.parts[index];
    const about = part.about && part.kind !== RECORDED && el('p', { class: 'partly', text: part.about });
    row.append(...[about, saidLastTime(item, part, questions)].filter(Boolean));
  });
  view.querySelector('.qs').append(...[saidLastTime(item, null, questions)].filter(Boolean));
  new ResizeObserver(() => {
    widen(rows);
    view.querySelectorAll('.last-time').forEach(fold);
  }).observe(element[0]);
  rows.before(el('div', { class: 'to-know', hidden: !item.to_know.length }, item.to_know.map((text) => el('p', { text }))));
  player.changed = () => {
    show();
    player.tracks.forEach((track, index) => showLayer(track, index + 1));
  };
  player.applyMix();
  return { ...built, together: { flip: () => player.flipNoises() } };
}
