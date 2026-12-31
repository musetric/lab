import assert from 'node:assert/strict';
import { test } from 'node:test';

import { loopTime, playbackRange } from './web/base/loop.js';

test('the right boundary belongs to the next pass', () => {
  const range = { start: 0.75, end: 1.25 };
  assert.equal(loopTime(1, range), 1);
  assert.equal(loopTime(1.25, range), 0.75);
  assert.equal(loopTime(1.5, range), 1);
  assert.equal(loopTime(5001.25, range), 0.75);
  assert.equal(loopTime(5001.25, null), 5001.25);
});

test('the cursor wraps at the same context frames as the buffer sources', () => {
  const rate = 48000;
  const range = playbackRange({ start: 43437 / 44100, end: 70295 / 44100 }, rate);
  const width = Math.round((range.end - range.start) * rate);
  for (const i of [0, 1, 20, 5000]) {
    const time = range.start + (i * width + 50) / rate;
    assert.equal(Math.round((loopTime(time, range) - range.start) * rate), 50);
  }
});
