import { el } from './dom.js';
import { closeTicks } from './ticks.js';

function stateOf(tab, questions) {
  const required = tab.questions.filter((question) => !question.optional);
  const awaited = required.length ? required : tab.questions;
  if (awaited.length && awaited.every((question) => questions.answered(question))) return 'done';
  const any = tab.questions.some((question) => question.parts.some((part) => questions.answers.text(part.pid) !== ''));
  return any ? 'partial' : '';
}

export class Tabs {
  constructor(groups) {
    this.tabs = groups.map((group) => ({ ...group, dot: el('span', { class: 'dot' }) }));
    this.bar = el('div', { class: 'tabbar', role: 'tablist', hidden: groups.length < 2 }, this.tabs.map((tab, index) => {
      tab.button = el('button', { type: 'button', class: tab.aside ? 'tab aside' : 'tab', role: 'tab' }, [tab.dot, tab.name]);
      tab.button.addEventListener('click', () => {
        tab.button.blur();
        this.show(index);
      });
      return tab.button;
    }));
    this.panels = el('div', { class: 'panels' }, this.tabs.map((tab) => {
      tab.panel = el('div', { class: tab.aside ? 'tabpanel aside' : 'tabpanel', role: 'tabpanel', 'aria-label': tab.name }, tab.content);
      return tab.panel;
    }));
    this.show(0);
  }

  show(index) {
    closeTicks();
    this.at = index;
    this.tabs.forEach((tab, place) => {
      tab.button.setAttribute('aria-selected', place === index ? 'true' : 'false');
      tab.panel.classList.toggle('shown', place === index);
    });
  }

  step(delta) {
    this.show((this.at + delta + this.tabs.length) % this.tabs.length);
  }

  refresh(questions) {
    for (const tab of this.tabs) tab.dot.className = tab.aside ? 'dot' : 'dot ' + stateOf(tab, questions);
  }
}

export function byTab(questions) {
  const groups = new Map();
  for (const question of questions) {
    if (!groups.has(question.tab)) groups.set(question.tab, []);
    groups.get(question.tab).push(question);
  }
  return [...groups];
}
