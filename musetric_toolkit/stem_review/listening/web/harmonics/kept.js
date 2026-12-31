import { kept as keptBefore } from './kept-plain.js';

const STARTS_OFF = 'lift_quiet';

export { keep } from './kept-plain.js';

export function kept(name) {
  return name === STARTS_OFF ? 0 : keptBefore(name);
}
