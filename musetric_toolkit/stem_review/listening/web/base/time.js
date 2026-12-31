const LONG_SECONDS = 60;

export function isLong(duration) {
  return duration >= LONG_SECONDS;
}

export function clockTo(seconds, digits) {
  const time = isFinite(seconds) && seconds > 0 ? seconds : 0;
  const scale = 10 ** digits;
  const units = Math.round(time * scale);
  const minutes = Math.floor(units / (60 * scale));
  const rest = (units - minutes * 60 * scale) / scale;
  return minutes + ':' + (rest < 10 ? '0' : '') + rest.toFixed(digits);
}

export function clock(seconds, tenths) {
  return clockTo(seconds, tenths ? 1 : 0);
}

export function moment(seconds, duration, digits = 1) {
  return isLong(duration) ? clockTo(seconds, digits) : seconds.toFixed(digits) + ' s';
}
