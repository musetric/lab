import { el } from './dom.js';
import { keep, kept } from './kept.js';

const COOKIE = 'voices_together';
const controls = [];

let together = kept(COOKIE) !== 0;

function flip() {
  together = !together;
  keep(COOKIE, together ? 1 : 0);
  for (const control of controls) control.show();
}

export function togetherControl(tracks, player) {
  if (!tracks.some((track) => track.joins)) return null;
  const button = el('button', { type: 'button', class: 'tg together', title: 'On: one row for all the voices of a network. Off: the lead and the other voices apart (V)' }, ['All voices together']);
  button.addEventListener('click', () => {
    button.blur();
    flip();
  });
  const control = {
    element: button,
    flip,
    show() {
      button.setAttribute('aria-pressed', together ? 'true' : 'false');
      player.joinVoices(together);
      player.shown().forEach((track, index) => track.label(index + 1, together && track.together || track.name));
      for (const track of tracks) track.row.hidden = !player.shown().includes(track);
    }
  };
  controls.push(control);
  control.show();
  return control;
}
