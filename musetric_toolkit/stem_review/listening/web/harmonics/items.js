import { el } from './dom.js';
import { labelOf as songLabel, renderItem as renderSong } from './items-songs.js';

const HINTS = [[' noise on, off', ' voice, overtones'], [' song', ' note']];
const BESIDE_ITS_BUTTON = ' the whole song';
const ONLY = { whole: 'Only the whole voice', overtones: 'Only the overtones', between: 'Only what lies between them' };
const TYPING = 'textarea, input:not([type="checkbox"]):not([type="range"])';

export function labelOf(item) {
  const label = songLabel(item);
  if (item.new) label.prepend(el('span', { class: 'tag new', text: 'new' }), ' ');
  return label;
}

function hints(view) {
  const hint = (text) => [...view.querySelectorAll('.keys > span')].find((span) => span.lastChild.data === text);
  for (const [known, text] of HINTS) hint(known).lastChild.data = text;
  hint(BESIDE_ITS_BUTTON).remove();
  view.querySelector('.keys > span').after(el('span', null, [el('kbd', { text: 'L' }), ' loop']));
}

function loopButton(view, player) {
  const made = el('button', { type: 'button', class: 'tg', title: 'Play the note over and over (L)' }, ['loop']);
  made.addEventListener('click', () => {
    made.blur();
    player.turnLoop();
  });
  document.addEventListener('keydown', (event) => {
    if (view.hidden || event.code !== 'KeyL' || event.ctrlKey || event.metaKey || event.altKey || event.target.matches?.(TYPING)) return;
    player.turnLoop();
  });
  return made;
}

function heads(rows, loop, question) {
  const [first, second] = rows.querySelectorAll('.over');
  const whole = first.querySelector('.tg');
  const overtones = second.querySelector('.tg');
  whole.textContent = 'the whole voice';
  whole.title = 'The note as it was sung (0)';
  overtones.textContent = 'only the overtones';
  overtones.title = 'The whole voice or only its overtones (V)';
  first.querySelector('.asked').remove();
  first.append(overtones, loop);
  second.replaceChildren(el('span', { class: 'asked', text: question }));
  rows.lastElementChild.before(second);
}

function ourAnswer(answer, preliminary) {
  return el('div', { class: 'answer' }, [
    el('p', null, [el('b', { text: 'What sounds between the overtones:' }), ' ', el('span', { text: answer })]),
    el('p', { text: preliminary })
  ]);
}

export function renderItem(item, round, questions) {
  const built = renderSong(item, round, questions);
  const { view, player } = built;
  const rows = view.querySelector('.tracks');
  const loop = loopButton(view, player);
  view.classList.add('passage', 'note');
  document.getElementById('nav').classList.add('note-list');
  view.querySelector('.qs').hidden = true;
  if (item.answer) view.querySelector('.details').prepend(ourAnswer(item.answer, round.meta.preliminary));
  hints(view);
  heads(rows, loop, round.meta.part_kinds.noise.question);
  const { changed } = player;
  player.changed = () => {
    changed();
    loop.setAttribute('aria-pressed', player.loops ? 'true' : 'false');
    player.tracks.forEach((track, index) => {
      track.soloButton.title = ONLY[track.key] + ' (' + (index + 1) + ')';
    });
  };
  player.changed();
  return built;
}
