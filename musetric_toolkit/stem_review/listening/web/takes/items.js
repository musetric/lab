import { keepHeardWith } from './heard-with.js';
import { renderItem as renderLayers } from './items-layers.js';
import { labelOf, renderItem as renderTake } from './items-take.js';
import { withLayers } from './player.js';
import { showSaid } from './said-last-time.js';

const ABOUT = 'On the noise of the room you wrote:';

export { labelOf };

function renderAfter(item, round, questions) {
  const built = withLayers(() => renderLayers(item, round, questions));
  keepHeardWith(item, built, questions.answers);
  showSaid(built.view, ['.0', '.1'].map((end) => questions.answers.text(item.earlier + end)).filter(Boolean), ABOUT);
  return built;
}

export function renderItem(item, round, questions) {
  return (item.earlier ? renderAfter : renderTake)(item, round, questions);
}
