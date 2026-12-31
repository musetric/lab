import assert from 'node:assert/strict';
import { test } from 'node:test';

import { captureMix, captureTime, layerNames, recall } from './web/builder/context.js';

const item = {
  bounds: { start: 441000, end: 529200, rate: 44100 },
  mode: 'difference',
  parts: [
    { file: 'raw', name: 'Original', layer: 'whole' },
    { file: 'clean', name: 'Cleaned', layer: 'candidate', way: 0 },
    { file: '_delta-clean', name: 'Removed', layer: 'difference', way: 0 }
  ]
};

function player() {
  return {
    layered: true, way: 0, playing: true,
    tracks: item.parts.map(({ file }, i) => ({ key: file, on: i === 1, solo: i === 2, audible: i === 2 })),
    loop: { range: { start: 0.5, end: 1.5 }, change(range) { this.range = range; } },
    timeline: { view: { start: 0.25, span: 1.5, low: 7, high: 12, version: 3 } },
    position: 1.25,
    time() { return this.position; },
    stop() { this.playing = false; },
    seek(time, exact) { assert.ok(exact); this.position = time; },
    applyMix() { this.applied = true; }
  };
}

test('a saved interval uses source frames and restores its zoom without switching the mix', () => {
  const p = player();
  const time = captureTime(item, p);
  assert.deepEqual(time, {
    start: 463050, end: 507150, cursor: 496125,
    view: { start: 452025, end: 518175, low_hz: 128, high_hz: 4096 }
  });
  p.loop.range = null;
  p.timeline.view.start = 0;
  p.timeline.view.low = 5;
  p.position = 0;
  recall(item, p, { time, mix: null });
  assert.deepEqual(captureTime(item, p), time);
  assert.ok(!p.playing && !p.applied);
});

test('point recall clears a later loop and stays within the last frame', () => {
  const p = player();
  p.loop.range = null;
  p.position = 2;
  const time = captureTime(item, p);
  assert.equal(time.start, item.bounds.end - 1);
  assert.equal(time.end, null);
  p.loop.range = { start: 0, end: 1 };
  recall(item, p, { time });
  assert.equal(p.loop.range, null);
  assert.equal(p.position, 88199 / 44100);
});

test('mix recall restores the version and solo without moving the playhead or loop', () => {
  const p = player();
  const mix = captureMix(item, p, 18, true);
  assert.equal(layerNames(item, mix), 'Removed · Cleaned · Lift silence');
  p.tracks[2].solo = false;
  p.way = 1;
  p.position = 0.75;
  recall(item, p, { mix });
  assert.ok(p.applied && p.tracks[2].solo && !p.playing);
  assert.equal(p.way, 0);
  assert.equal(p.position, 0.75);
  assert.deepEqual(p.loop.range, { start: 0.5, end: 1.5 });
  p.allOn = true;
  assert.deepEqual(captureMix(item, p, 0, false).layers, ['raw']);
});
