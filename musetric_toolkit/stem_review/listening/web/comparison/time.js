import * as plain from './time-plain.js';

let start = 0;

export function startAt(seconds) {
  start = seconds;
}

export function isLong(duration) {
  return start > 0 || plain.isLong(duration);
}

export function clockTo(seconds, digits) {
  return plain.clockTo(start + (seconds > 0 ? seconds : 0), Number.isInteger(start) ? digits : Math.max(1, digits));
}

export function clock(seconds, tenths) {
  const whole = Math.abs(seconds - Math.round(seconds)) < 0.05;
  return clockTo(seconds, tenths || !whole ? 1 : 0);
}

export function moment(seconds, duration, digits) {
  return start ? clockTo(seconds, digits ?? 1) : plain.moment(seconds, duration, digits);
}
