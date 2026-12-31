import { layerNames } from './context.js';
import { el } from './dom.js';
import { clockTo } from './time-plain.js';

export function button(text, title, action) {
  const node = el('button', { class: 'btn', type: 'button', text, title, 'aria-label': title });
  node.addEventListener('click', () => {
    node.blur();
    action();
  });
  return node;
}

function stamp(item, audio) {
  const at = (frame) => clockTo(frame / item.bounds.rate, 3);
  return audio.end === null ? at(audio.start) : at(audio.start) + '–' + at(audio.end);
}

export function tag(text) {
  return el('span', { class: 'comment-tag', text });
}

export function labelEditor(note, readOnly, save) {
  const box = el('div', { class: 'comment-labels' });
  const input = el('input', { type: 'text', hidden: true, placeholder: 'Labels, comma separated', 'aria-label': 'Comment labels' });
  const edit = button('', 'Edit comment labels', () => {
    edit.hidden = true;
    input.hidden = false;
    input.value = note.labels.join(', ');
    input.focus();
  });
  function show() {
    edit.replaceChildren(...(note.labels.length ? note.labels.map(tag) : ['+ Label']));
  }
  show();
  input.addEventListener('input', () => {
    note.labels = [...new Set(input.value.split(',').map((label) => label.trim()).filter(Boolean))];
    save();
  });
  input.addEventListener('keydown', (event) => {
    if (event.key === 'Enter') input.blur();
  });
  input.addEventListener('blur', () => {
    show();
    edit.hidden = false;
    input.hidden = true;
  });
  if (readOnly) box.append(...note.labels.map(tag));
  else box.append(edit, input);
  return box;
}

export function marker(item, entry, restore, change) {
  const { time, mix } = entry;
  const box = el('div', { class: 'comment-marker' });
  function part(key, text, title) {
    const chip = button(text, 'Restore ' + title + (time && mix ? ' with paired time and mix' : ''), restore);
    chip.classList.add('marker-' + key);
    box.append(chip);
    if (change) box.append(button('×', 'Remove ' + key + ' · ' + text, () => change(key)));
  }
  if (time) part('time', stamp(item, time), stamp(item, time));
  if (mix) {
    const layers = layerNames(item, mix);
    part('mix', layers, layers + ' · +' + mix.loudness_db + ' dB');
  }
  if (change && !(time && mix)) {
    const title = time ? 'Attach current mix to this time' : 'Attach current time to this mix';
    const join = button('+', title, () => change(time ? 'mix' : 'time'));
    join.classList.add('marker-join');
    box.append(join);
  }
  return box;
}
