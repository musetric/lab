import { el } from './dom.js';
import { renderItem as renderBefore } from './items-before.js';

export { labelOf } from './items-before.js';

const WHOLE = 0;

function button(name, title, onClick) {
  const made = el('button', { type: 'button', class: name, title });
  made.addEventListener('click', () => {
    made.blur();
    onClick();
  });
  return made;
}

function pressed(made, on) {
  made.setAttribute('aria-pressed', on ? 'true' : 'false');
}

function waySwitch(names, player) {
  const buttons = names.map((name, way) => button('tg', 'Change the cleaning, the cursor stays (V)', () => player.turnTo(way)));
  buttons.forEach((made, way) => {
    made.textContent = names[way];
  });
  return { element: el('div', { class: 'ways', role: 'group' }, buttons), show: () => buttons.forEach((made, way) => pressed(made, way === player.way)) };
}

function wholeRow(player) {
  const track = player.tracks[WHOLE];
  const all = button('tg all', 'Switch all layers on (0)', () => player.clearSolo());
  all.textContent = 'all layers';
  track.row.querySelector('.tnum').textContent = '0';
  track.row.querySelector('.tbtns').replaceChildren(all);
  track.onButton = null;
  track.soloButton = null;
  return () => {
    pressed(all, player.allOn);
    track.row.classList.toggle('off', !player.allOn);
  };
}

function showLayer(track, number) {
  track.row.hidden = number === 0;
  if (!number) return;
  track.label(number, track.name);
  track.onButton.title = 'Layer on or off (Shift+' + number + ')';
  track.soloButton.title = 'Only this layer (' + number + ')';
  track.onButton.textContent = track.on ? 'layer on' : 'layer off';
  track.soloButton.textContent = 'alone';
  pressed(track.onButton, track.on);
  pressed(track.soloButton, track.solo);
  track.row.classList.toggle('off', !track.audible);
  track.row.classList.toggle('raised', track.audible && track.level !== 1);
}

function hints(view, several) {
  const keys = view.querySelector('.keys');
  const say = (known, text) => {
    const found = [...keys.childNodes].find((span) => span.lastChild.data === known);
    if (found) found.lastChild.data = text;
  };
  say(' solo', ' only this layer');
  say(' on/off', ' layer on, off');
  say(' clear solo', ' all layers');
  if (several) keys.prepend(el('span', null, [el('kbd', { text: 'V' }), ' the other cleaning']));
}

function toldBefore(told, questions) {
  const [ticks, words] = [0, 1].map((part) => questions.answers.text(told.question + '.' + part));
  return el('div', { class: 'told' }, [
    el('div', { class: 'told-about', text: told.about }),
    ticks ? el('div', { class: 'told-ticks', text: ticks }) : null,
    words ? el('div', { class: 'told-words', text: words }) : null
  ]);
}

export function renderItem(item, round, questions) {
  const built = renderBefore(item, round, questions);
  if (!item.parts?.some((part) => part.layer)) return built;
  const { view, player } = built;
  const names = item.ways ?? [];
  player.takeLayers(item.parts, Math.max(1, names.length), item.opens_with);
  view.classList.add('layered');
  if (item.told) view.querySelector('.qs').append(toldBefore(item.told, questions));
  const showWhole = wholeRow(player);
  const ways = names.length ? waySwitch(names, player) : null;
  if (ways) player.tracks[WHOLE].row.after(ways.element);
  hints(view, !!ways);
  player.changed = () => {
    const shown = player.shown();
    showWhole();
    ways?.show();
    for (const track of player.tracks.slice(1)) showLayer(track, shown.indexOf(track) + 1);
  };
  player.applyMix();
  return ways ? { ...built, together: { flip: () => player.turnTo((player.way + 1) % names.length) } } : built;
}
