import { el } from './dom.js';

export function growingField(attrs, lines = 1) {
  return el('div', { class: 'grow' }, [el('textarea', { ...attrs, rows: lines })]);
}

export function fitToText(node) {
  const box = node.parentElement;
  if (box.classList.contains('grow')) box.dataset.text = node.value;
}
