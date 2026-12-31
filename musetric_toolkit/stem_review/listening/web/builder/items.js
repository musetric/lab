import { attachComments } from './comments.js';
import { dataUrl, el } from './dom.js';
import { questionTabs } from './items-before.js';
import { renderItem as renderReview } from './items-review.js';
import { setSide } from './side.js';
import { Tabs } from './tabs.js';

export { labelOf } from './items-review.js';

function material(item) {
  return [
    item.context && el('div', { class: 'context', text: item.context }),
    item.images.map(({ src, caption }) => el('figure', null, [
      el('a', { href: dataUrl(src), target: '_blank', rel: 'noopener' }, [
        el('img', { src: dataUrl(src), alt: caption, loading: 'lazy' })
      ]),
      el('figcaption', { text: caption })
    ]))
  ];
}

function card(item, questions) {
  const progress = el('div', { class: 'prog' });
  const reading = el('div', { class: 'tracks reading' }, [
    material(item),
    item.notes.map((text) => el('p', { text })),
    item.said.map(({ text }) => el('p', { text: 'Earlier: ' + text }))
  ]);
  const groups = questionTabs(item, 1, null, questions);
  const tabs = groups.length > 1 ? new Tabs([{ name: 'Material', content: reading, questions: [] }, ...groups]) : null;
  const view = el('section', { class: 'view reading-view' + (tabs ? ' fitted' : ''), 'data-item': item.id, hidden: true }, [
    el('div', { class: 'head' }, [el('div', { class: 'badge', text: item.id }), el('div', { class: 'htitle', text: item.title }), progress]),
    tabs ? tabs.panels : [reading, groups[0].content]
  ]);
  return { view, progress, tabs };
}

function search(items) {
  const nav = document.getElementById('nav');
  const box = el('input', { type: 'search', placeholder: 'Find an item', 'aria-label': 'Find an item' });
  const next = el('button', { class: 'btn', type: 'button', text: 'Next open', title: 'Next unfinished item in this search' });
  const names = items.map((item) => [item.id, item.group, item.title, item.artist, item.role, ...item.parts.map((part) => part.name)].join(' ').toLowerCase());
  const buttons = () => [...nav.querySelectorAll('.nav-item')];
  box.addEventListener('input', () => {
    const query = box.value.toLowerCase().trim();
    buttons().forEach((button, i) => { button.hidden = !names[i].includes(query); });
    for (const hint of nav.querySelectorAll('.nav-hint')) hint.hidden = !!query;
  });
  box.addEventListener('keydown', (event) => {
    if (event.key === 'Enter') buttons().find((button) => !button.hidden)?.click();
  });
  next.addEventListener('click', () => {
    const all = buttons();
    const after = all.findIndex((button) => button.classList.contains('current')) + 1;
    const open = [...all.slice(after), ...all.slice(0, after)].find((button) => !button.hidden && !button.querySelector('.dot.done'));
    if (open) open.click();
    else next.textContent = 'All done';
  });
  queueMicrotask(() => {
    const hint = nav.querySelector('.nav-sep + .nav-hint');
    if (hint) hint.textContent = 'Use ↑ and ↓ to move between items.';
  });
  nav.before(el('div', { class: 'find' }, [box, next]));
  document.addEventListener('input', () => { next.textContent = 'Next open'; });
}

export function renderItem(item, round, questions) {
  if (round.items[0] === item) {
    setSide(round.meta.about, round.items, questions);
    search(round.items);
    if (!round.items.some((one) => one.parts.length)) document.getElementById('loudness').hidden = true;
  }
  questions.begin(item);
  const built = item.parts.length ? renderReview(item, round, questions) : card(item, questions);
  questions.connect(built.player);
  attachComments(item, built, questions);
  if (!item.parts.length) return built;
  const { view, player } = built;
  if (item.context || item.images.length) view.querySelector('.details').prepend(...material(item).flat().filter(Boolean));
  if (item.mode === 'mix') {
    view.classList.add('mix');
    player.mix = true;
    if (player.tracks.length > 1) {
      view.querySelector('.keys span').remove();
      built.together = null;
    }
  }
  return built;
}
