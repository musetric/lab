import { Tabs as SharedTabs } from './tabs-plain.js';

export { byTab } from './tabs-plain.js';

const TRACKS = 0;

export class Tabs extends SharedTabs {
  constructor(groups) {
    super(groups);
    this.panels.prepend(this.bar);
    this.bar = null;
  }

  show(index) {
    super.show(index === TRACKS ? TRACKS + 1 : index);
    this.tabs[TRACKS].panel.classList.add('shown');
  }

  step(delta) {
    const asked = this.tabs.length - 1;
    this.show(1 + (this.at - 1 + delta + asked) % asked);
  }
}
