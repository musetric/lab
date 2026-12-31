import { el } from './dom.js';

export function showSaid(view, texts, who = 'You wrote:') {
  view.classList.add('against-last-time');
  if (texts.length) view.querySelector('.foot').after(el('div', { class: 'said-last-time' }, [el('span', { class: 'who', text: who }), texts.map((text) => el('span', { text }))]));
}
