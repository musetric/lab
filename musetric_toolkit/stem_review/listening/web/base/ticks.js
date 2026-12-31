import { el } from './dom.js';

const JOIN = ' + ';
const GAP = 4;
const EDGE = 8;

let sheet = null;

function chosen(value) {
  return value ? value.split(JOIN) : [];
}

function groupsOf(options, given) {
  const groups = Array.isArray(options) ? [['', options]] : Object.entries(options);
  const known = new Set(groups.flatMap(([, list]) => list));
  const earlier = given.filter((option) => !known.has(option));
  return earlier.length ? [...groups, ['You said before', earlier]] : groups;
}

export function closeTicks() {
  if (!sheet) return;
  sheet.box.remove();
  sheet.button.setAttribute('aria-expanded', 'false');
  sheet = null;
}

function put(input, value) {
  input.value = value;
  for (const type of ['input', 'change']) input.dispatchEvent(new Event(type, { bubbles: true }));
}

function stand(box, button) {
  const from = button.getBoundingClientRect();
  const { width, height } = box.getBoundingClientRect();
  const above = from.top - GAP - height;
  const below = Math.min(from.bottom + GAP, window.innerHeight - EDGE - height);
  box.style.left = Math.max(EDGE, Math.min(from.left, window.innerWidth - EDGE - width)) + 'px';
  box.style.top = Math.max(EDGE, above >= EDGE ? above : below) + 'px';
}

function openTicks(button, input, options, label) {
  closeTicks();
  const groups = groupsOf(options, chosen(input.value));
  const boxes = [];
  const box = el('div', { class: 'sheet-ticks', role: 'dialog', 'aria-label': label }, groups.map(([title, list]) => el('fieldset', null, [
    title ? el('legend', { text: title }) : null,
    list.map((option) => {
      const tick = el('input', { type: 'checkbox', value: option });
      tick.checked = chosen(input.value).includes(option);
      tick.addEventListener('change', () => put(input, boxes.filter((one) => one.checked).map((one) => one.value).join(JOIN)));
      boxes.push(tick);
      return el('label', null, [tick, option]);
    })
  ])));
  document.body.appendChild(box);
  stand(box, button);
  button.setAttribute('aria-expanded', 'true');
  sheet = { box, button };
}

export function showTicks(input) {
  const button = input.previousElementSibling;
  button.textContent = input.value || button.dataset.empty;
  button.classList.toggle('answered', input.value !== '');
}

export function ticksField(pid, options, label, empty = 'choose') {
  const button = el('button', { type: 'button', class: 'pick', 'aria-haspopup': 'dialog', 'aria-expanded': 'false', 'aria-label': label, 'data-empty': empty, text: empty });
  const input = el('input', { type: 'hidden', 'data-pid': pid });
  button.addEventListener('click', () => {
    button.blur();
    if (sheet?.button === button) closeTicks();
    else openTicks(button, input, options, label);
  });
  return el('div', { class: 'ticks' }, [button, input]);
}

for (const type of ['pointerdown', 'focusin']) {
  document.addEventListener(type, (event) => {
    if (sheet && !sheet.box.contains(event.target) && !sheet.button.contains(event.target)) closeTicks();
  }, true);
}
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape') closeTicks();
});
window.addEventListener('resize', closeTicks);
