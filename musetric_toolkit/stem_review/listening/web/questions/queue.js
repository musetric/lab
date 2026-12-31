import { el } from './dom.js';
import { Questions as MarkQuestions } from './questions-marks.js';

function lift(cells) {
  const view = cells[0].closest('.view');
  view.querySelector('.tracks').before(el('div', { class: 'qs' }, cells));
}

export class Questions extends MarkQuestions {
  row(itemId, question, n, seek) {
    const cells = super.row(itemId, question, n, seek);
    if (question.first) queueMicrotask(() => lift(cells));
    return cells;
  }
}
