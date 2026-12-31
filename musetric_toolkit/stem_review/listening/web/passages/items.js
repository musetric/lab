import { labelOf, renderItem as renderSong } from './items-songs.js';

const HINTS = [[' noise on, off', ' voice, recording'], [' song', ' passage']];
const BESIDE_ITS_BUTTON = ' the whole song';
const ONLY = { voice: 'Only the voice', noise: 'Only the noise', headphones: 'Only the sound of the headphones' };
const ONLY_COMMENT = 'noise';

export { labelOf };

function hints(view) {
  const hint = (text) => [...view.querySelectorAll('.keys > span')].find((span) => span.lastChild.data === text);
  for (const [known, text] of HINTS) hint(known).lastChild.data = text;
  hint(BESIDE_ITS_BUTTON).remove();
}

function oneHead(rows, heading) {
  const [first, second] = rows.querySelectorAll('.over');
  const whole = first.querySelector('.tg');
  const alone = second.querySelector('.tg');
  whole.textContent = 'the whole recording';
  whole.title = 'The voice, the noise and the headphones together (0)';
  alone.textContent = 'only the voice';
  alone.title = 'The voice alone or the whole recording (V)';
  whole.after(alone);
  first.querySelector('.asked').textContent = heading;
  second.remove();
}

function onlyComment(item, rows, questions) {
  rows.querySelector('.trow.' + ONLY_COMMENT + ' .tmain').remove();
  questions.ofItem(item.id).find((question) => question.qid === 'set' + item.id + '.' + ONLY_COMMENT).parts.shift();
}

export function renderItem(item, round, questions) {
  const built = renderSong(item, round, questions);
  const { view, player } = built;
  const rows = view.querySelector('.tracks');
  view.classList.add('passage');
  hints(view);
  oneHead(rows, round.meta.heading);
  onlyComment(item, rows, questions);
  const { changed } = player;
  player.changed = () => {
    changed();
    rows.classList.toggle('raised', player.raised);
    player.tracks.forEach((track, index) => {
      track.soloButton.title = ONLY[track.kind] + ' (' + (index + 1) + ')';
    });
  };
  player.changed();
  return built;
}
