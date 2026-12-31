export function captureTime(item, player) {
  const { start, end, rate } = item.bounds;
  const frame = (time) => Math.min(end, Math.max(start, start + Math.round(time * rate)));
  const range = player.loop.range;
  const first = range ? frame(range.start) : start;
  const last = range ? frame(range.end) : end;
  const cursor = Math.max(first, Math.min(last - 1, frame(player.time())));
  const { view } = player.timeline;
  return {
    start: range ? first : cursor, end: range ? last : null, cursor,
    view: { start: frame(view.start), end: frame(view.start + view.span), low_hz: 2 ** view.low, high_hz: 2 ** view.high }
  };
}

export function captureMix(item, player, loudness, lift) {
  const keys = (property) => player.tracks.filter((track) => track[property]).map((track) => track.key);
  const version = item.parts.find((part) => part.layer === 'candidate' && part.way === player.way);
  return {
    mode: item.mode, version: version?.file ?? null,
    enabled: keys('on'), solo: keys('solo'),
    layers: player.layered && player.allOn ? [player.tracks[0].key] : keys('audible'),
    loudness_db: loudness, lift
  };
}

export function recall(item, player, { time, mix }) {
  if (player.playing) player.stop();
  if (mix) {
    if (mix.version) player.way = item.parts.find((part) => part.file === mix.version).way;
    for (const track of player.tracks) {
      track.on = mix.enabled.includes(track.key);
      track.solo = mix.solo.includes(track.key);
    }
    player.applyMix();
  }
  if (!time) return;
  const seconds = (frame) => (frame - item.bounds.start) / item.bounds.rate;
  player.loop.change(time.end === null ? null : { start: seconds(time.start), end: seconds(time.end) });
  const { view } = player.timeline;
  view.start = seconds(time.view.start);
  view.span = seconds(time.view.end) - view.start;
  view.low = Math.log2(time.view.low_hz);
  view.high = Math.log2(time.view.high_hz);
  view.version++;
  player.seek(seconds(time.cursor), true);
}

export function layerNames(item, mix) {
  const part = (key) => item.parts.find((one) => one.file === key);
  const names = mix.layers.map((key) => part(key).name);
  if (mix.version && !mix.layers.includes(mix.version)) names.push(part(mix.version).name);
  if (!mix.layers.length) names.unshift('Muted');
  if (mix.lift) names.push('Lift silence');
  return names.join(' · ');
}
