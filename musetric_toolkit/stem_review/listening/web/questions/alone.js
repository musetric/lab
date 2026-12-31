import { el } from './dom.js';
import { Questions as PlainQuestions } from './questions-plain.js';
import { clock } from './time.js';

const WATCH_MS = 40;
const MOVED_SECONDS = 1;

let stopCurrent = null;

function playAlone(player, place, button) {
  const pressedAgain = button.getAttribute('aria-pressed') === 'true';
  if (stopCurrent) stopCurrent(true);
  if (pressedAgain) return;
  const solos = player.tracks.map((track) => track.solo);
  for (const track of player.tracks) track.solo = track.key === place.track;
  player.applyMix();
  button.setAttribute('aria-pressed', 'true');
  player.start(place.from);
  const end = (stop) => {
    clearInterval(watch);
    stopCurrent = null;
    button.setAttribute('aria-pressed', 'false');
    if (stop && player.playing) player.stop();
    player.tracks.forEach((track, index) => { track.solo = solos[index]; });
    player.applyMix();
    if (stop && player.opened) player.seek(place.from);
  };
  const watch = setInterval(() => {
    if (!player.playing) {
      end(false);
      return;
    }
    const time = player.time();
    const moved = time < place.from - MOVED_SECONDS || time > place.to + MOVED_SECONDS;
    if (moved || time >= place.to) end(!moved);
  }, WATCH_MS);
  stopCurrent = end;
}

function aloneButton(itemId, place) {
  const button = el('button', {
    type: 'button', class: 'at alone', 'aria-pressed': 'false', title: 'Play this track alone; press again to stop'
  }, ['▶ ' + clock(place.from) + ' to ' + clock(place.to)]);
  button.addEventListener('click', () => {
    button.blur();
    playAlone(window.listening.players[itemId], place, button);
  });
  return button;
}

export class Questions extends PlainQuestions {
  row(itemId, question, n, seek) {
    const cells = super.row(itemId, question, n, seek);
    for (const place of question.alone ?? []) cells[1].append(aloneButton(itemId, place));
    question.parts.forEach((part, index) => {
      if (!part.alone) return;
      const choice = cells[2].querySelector('[data-pid="' + question.id + '.' + index + '"]').closest('.ticks');
      const line = choice.closest('.place') ?? el('div', { class: 'place' });
      if (!line.contains(choice)) {
        choice.replaceWith(line);
        line.append(choice);
      }
      line.prepend(aloneButton(itemId, part.alone));
    });
    return cells;
  }
}
