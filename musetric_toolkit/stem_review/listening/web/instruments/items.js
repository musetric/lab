import { keepHeardWith } from './heard-with.js';
import { labelOf, renderItem as renderSong } from './items-songs.js';

const KEPT_HINTS = [' play', ' 2 s', '+wheel time', '+wheel pitch', ' song'];

export { labelOf };

function hints(view) {
  for (const span of [...view.querySelectorAll('.keys > span')]) {
    if (!KEPT_HINTS.includes(span.lastChild.data)) span.remove();
    else if (span.lastChild.data === ' song') span.lastChild.data = ' passage';
  }
}

export function renderItem(item, round, questions) {
  const built = renderSong(item, round, questions);
  const { view } = built;
  const [first, second] = view.querySelectorAll('.over');
  view.classList.add('passage', 'one-track');
  view.querySelector('.qs').hidden = true;
  hints(view);
  first.replaceChildren(first.querySelector('.asked'));
  second.remove();
  keepHeardWith(item, built, questions.answers);
  return built;
}
