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
  const tabs = new Tabs([{ name: 'Material', content: reading, questions: [] }, ...groups]);
  const view = el('section', { class: 'view reading-view fitted', 'data-item': item.id, hidden: true }, [
    el('div', { class: 'head' }, [el('div', { class: 'badge', text: item.id }), el('div', { class: 'htitle', text: item.title }), progress]),
    tabs.panels
  ]);
  return { view, progress, tabs };
}

export function renderItem(item, round, questions) {
  if (round.items[0] === item) {
    setSide(round.meta.about, round.items, questions);
    queueMicrotask(() => document.querySelector('#nav .nav-sep + .nav-hint')?.remove());
    if (!round.items.some((one) => one.parts.length)) document.getElementById('loudness').hidden = true;
  }
  questions.begin(item);
  const display = item.questions.some((field) => field.tab) ? item : {
    ...item, questions: item.questions.map((field) => ({ ...field, tab: 'Review' }))
  };
  const built = item.parts.length ? renderReview(display, round, questions) : card(display, questions);
  questions.connect(built.player);
  attachComments(item, built, questions);
  if (!item.parts.length) return built;
  const { view, player } = built;
  if (player.layered) player.tracks[0].row.remove();
  const foot = view.querySelector('.foot');
  foot.querySelector('.keys').remove();
  if (!foot.childElementCount) foot.remove();
  if (item.context || item.images.length) view.querySelector('.details').prepend(...material(item).flat().filter(Boolean));
  if (item.mode === 'mix') {
    view.classList.add('mix');
    player.mix = true;
    if (player.tracks.length > 1) built.together = null;
  }
  return built;
}
