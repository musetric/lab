import { el } from './dom.js';

let set = false;

export function setSide(about, items, questions) {
  if (set) return;
  set = true;
  if (about.length) document.getElementById('nav').before(el('div', { class: 'about' }, about.map((text) => el('p', { text }))));
  const all = document.getElementById('total');
  const shown = el('span', { class: 'total' });
  const ids = items.filter((item) => !item.if_you_like).map((item) => item.id);
  all.hidden = true;
  all.after(shown);
  new MutationObserver(() => {
    const ready = ids.map((id) => questions.stats(id)).filter(({ done, total }) => done === total);
    shown.textContent = 'items ' + ready.length + ' of ' + ids.length;
  }).observe(all, { childList: true });
}
