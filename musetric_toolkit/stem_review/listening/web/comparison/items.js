import { el } from './dom.js';
import { keepHeardWith } from './heard-with.js';
import { labelOf as labelOfLayers, renderItem as renderLayers } from './items-layers.js';
import { showSaid } from './said-last-time.js';
import { setSide } from './side.js';
import { startAt } from './time.js';

export function labelOf(item) {
  return item.if_you_like ? el('span', { class: 'if-you-like', hidden: true }) : labelOfLayers(item);
}

let opened = false;

function showItsGroup() {
  const button = document.querySelector('.nav-item.current');
  let top = button;
  while (top.previousElementSibling && !top.matches('.nav-hint')) top = top.previousElementSibling;
  top.scrollIntoView({ block: 'start' });
  button.scrollIntoView({ block: 'nearest' });
}

function openAt(id, items) {
  if (opened) return;
  opened = true;
  const asked = decodeURIComponent(location.hash.slice(1));
  const newest = items.slice(items.findIndex((item) => item.id === id));
  if (!newest.some((item) => item.id === asked)) history.replaceState(null, '', `#${id}`);
  requestAnimationFrame(showItsGroup);
}

function turnsTracks({ view, player }) {
  view.querySelector('.keys').prepend(el('span', null, [el('kbd', { text: 'V' }), ' the other one']));
  return { flip: () => player.flip(player.tracks[(player.tracks.findIndex((track) => track.audible) + 1) % player.tracks.length]) };
}

export function renderItem(item, round, questions) {
  setSide(round.meta.about, round.items, questions);
  openAt(round.meta.opens, round.items);
  startAt(item.starts_s ?? 0);
  const built = renderLayers(item, round, questions);
  const { view, player } = built;
  player.startsAt = item.starts_s ?? 0;
  view.classList.toggle('if-you-like', !!item.if_you_like);
  keepHeardWith(item, built, questions.answers);
  showSaid(view, item.said.map(({ text }) => text));
  return player.layered || player.tracks.length === 1 ? built : { ...built, together: turnsTracks(built) };
}
