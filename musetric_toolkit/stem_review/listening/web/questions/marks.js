import { el } from './dom.js';
import { Questions as AloneQuestions } from './questions-alone.js';
import { clock } from './time.js';

const POLL_MS = 50;
const SPAN = /(\d+):(\d\d(?:\.\d)?)\s*(?:–|-|to)\s*(\d+):(\d\d(?:\.\d)?)/g;

const fields = [];

function spans(text) {
  return [...text.matchAll(SPAN)].map((found) => [Number(found[1]) * 60 + Number(found[2]), Number(found[3]) * 60 + Number(found[4])]);
}

function bar(player, from, to, kind) {
  const line = el('div', { class: kind });
  const start = Math.min(from, to) / player.dur() * 100;
  const width = Math.abs(to - from) / player.dur() * 100;
  line.style.cssText = `position:absolute;bottom:0;height:7px;min-width:3px;pointer-events:none;z-index:3;background:${kind === 'marking' ? '#ffb347' : '#7dff9a'};left:${start}%;width:${width}%`;
  return line;
}

function draw(itemId) {
  const player = window.listening.players[itemId];
  const box = player.timeline.element.querySelector('.spec .grid');
  box.querySelectorAll('.marked, .marking').forEach((line) => line.remove());
  for (const field of fields.filter((one) => one.itemId === itemId)) {
    for (const [from, to] of spans(field.input.value)) box.appendChild(bar(player, from, to, 'marked'));
    if (field.from !== null) box.appendChild(bar(player, field.from, field.from, 'marking'));
  }
}

function press(field) {
  const time = window.listening.players[field.itemId].time();
  if (field.from === null) {
    field.from = time;
  } else {
    const [from, to] = [Math.min(field.from, time), Math.max(field.from, time)];
    const written = field.input.value.trim();
    field.input.value = (written ? written + '; ' : '') + clock(from, true) + '–' + clock(to, true);
    field.from = null;
    field.input.dispatchEvent(new Event('input', { bubbles: true }));
  }
  show(field);
}

function show(field) {
  field.button.textContent = field.from === null ? 'Mark: begins' : 'Mark: ends (began ' + clock(field.from, true) + ')';
  field.button.setAttribute('aria-pressed', field.from === null ? 'false' : 'true');
  draw(field.itemId);
}

function whenReady() {
  if (!window.listening) {
    setTimeout(whenReady, POLL_MS);
    return;
  }
  const drawAll = () => { for (const itemId of new Set(fields.map((field) => field.itemId))) draw(itemId); };
  drawAll();
  document.getElementById('panel').addEventListener('input', (event) => {
    const field = fields.find((one) => one.input === event.target);
    if (field) draw(field.itemId);
  });
}

whenReady();

export class Questions extends AloneQuestions {
  row(itemId, question, n, seek) {
    const cells = super.row(itemId, question, n, seek);
    if (!question.marks) return cells;
    const input = cells[2].querySelector('.grow > textarea');
    const button = el('button', {
      type: 'button', class: 'at mark', 'aria-pressed': 'false', title: 'Press when it begins and again when it ends. The two times are written into the field'
    }, ['Mark: begins']);
    const field = { itemId, input, button, from: null };
    fields.push(field);
    button.addEventListener('click', () => {
      button.blur();
      press(field);
    });
    input.parentElement.before(button);
    return cells;
  }
}
