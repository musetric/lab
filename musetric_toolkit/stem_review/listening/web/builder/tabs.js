import { el } from './dom.js';
import { Tabs as ReviewTabs } from './tabs-review.js';

export { byTab } from './tabs-review.js';

export class Tabs extends ReviewTabs {
  constructor(groups) {
    const used = new Set(groups.map((group) => group.name));
    let name = 'Comments';
    for (let n = 1; used.has(name); n++) name = 'Free comments' + (n === 1 ? '' : ' ' + n);
    const content = el('div', { class: 'comments' });
    super([...groups, { name, content, questions: [], comments: true }]);
    this.comments = this.tabs.at(-1);
    this.count = el('span', { class: 'comment-count' });
    this.comments.dot.remove();
    this.comments.button.append(this.count);
  }

  show(index) {
    super.show(index);
    const current = this.tabs[this.at];
    if (!current.comments) this.review = current;
  }
}
