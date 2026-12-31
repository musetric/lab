import { el } from './dom.js';
import { keep, kept } from './kept.js';

const MOST_DB = 36;
const USUAL_DB = 9;
const EASE_SECONDS = 0.5;
const EASE_DB = 40;
const TURN_SECONDS = 0.03;
const COOKIE = 'loudness_db';
const QUIET_COOKIE = 'lift_quiet';
const QUIET_LIFT_DB = 24;
const LIMITER = { threshold: -3, knee: 0, ratio: 20, attack: 0.001, release: 0.12 };
const AFTER_LIMITER_DB = -2;
const HELD_BACK = { fromDb: 18, mostDb: 3 };

const ratio = (db) => 10 ** (db / 20);
const afterLimiter = (loudness) => ratio(AFTER_LIMITER_DB - (HELD_BACK.mostDb * Math.max(0, loudness - HELD_BACK.fromDb)) / (MOST_DB - HELD_BACK.fromDb));

let db = Math.min(MOST_DB, kept(COOKIE) ?? USUAL_DB);
let lifts = kept(QUIET_COOKIE) === 1;
let context = null;
let input = null;
let boost = null;
let after = null;
let quiet = null;
let quietReady = null;
let woken = false;

async function addQuiet() {
  await context.audioWorklet.addModule(new URL('./quiet.js', import.meta.url));
  quiet = new AudioWorkletNode(context, 'lift-quiet', { channelCount: 2, channelCountMode: 'explicit', outputChannelCount: [2] });
  quiet.parameters.get('lift').value = lifts ? QUIET_LIFT_DB : 0;
  input.disconnect();
  input.connect(quiet).connect(boost);
}

function chain() {
  if (context) return;
  context = new AudioContext();
  input = context.createGain();
  boost = context.createGain();
  boost.gain.value = ratio(db - EASE_DB);
  const limiter = context.createDynamicsCompressor();
  for (const [name, value] of Object.entries(LIMITER)) limiter[name].value = value;
  after = context.createGain();
  after.gain.value = afterLimiter(db);
  input.connect(boost).connect(limiter).connect(after).connect(context.destination);
  quietReady = addQuiet().catch((error) => console.warn('Quiet parts cannot be lifted: ' + error.message));
}

export function loudOutput() {
  chain();
  return { context, input };
}

export async function wakeLoudness() {
  chain();
  if (context.state !== 'running') await context.resume();
  await quietReady;
  if (woken) return;
  woken = true;
  boost.gain.setValueAtTime(ratio(db - EASE_DB), context.currentTime);
  boost.gain.exponentialRampToValueAtTime(ratio(db), context.currentTime + EASE_SECONDS);
}

function slideControl() {
  const shown = el('span', { class: 'loud-db' });
  const slider = el('input', { type: 'range', min: '0', max: String(MOST_DB), step: '1', 'aria-label': 'Loudness' });
  const show = () => { shown.textContent = '+' + db + ' dB'; };
  slider.value = String(db);
  slider.addEventListener('input', (event) => {
    db = Number(slider.value);
    if (event.isTrusted) keep(COOKIE, db);
    after?.gain.setTargetAtTime(afterLimiter(db), context.currentTime, TURN_SECONDS);
    if (woken) {
      boost.gain.cancelScheduledValues(context.currentTime);
      boost.gain.setTargetAtTime(ratio(db), context.currentTime, TURN_SECONDS);
    }
    show();
  });
  slider.addEventListener('change', () => slider.blur());
  show();
  return el('label', { class: 'loud', title: 'How loud every item plays. Loud peaks are held by a limiter. Kept for all rounds.' }, ['Loudness', slider, shown]);
}

function quietControl() {
  const tick = el('input', { type: 'checkbox', checked: lifts });
  tick.addEventListener('change', (event) => {
    lifts = tick.checked;
    if (event.isTrusted) keep(QUIET_COOKIE, lifts ? 1 : 0);
    if (quiet) quiet.parameters.get('lift').value = lifts ? QUIET_LIFT_DB : 0;
    tick.blur();
  });
  return el('label', { class: 'lift', title: 'What is quiet in the tracks you hear, such as the pauses of a voice, plays up to ' + QUIET_LIFT_DB + ' dB louder. Singing stays as it is. Kept for all rounds.' }, [tick, 'Lift silence +' + QUIET_LIFT_DB + ' dB']);
}

export function loudnessControl() {
  return el('div', { class: 'loudness' }, [slideControl(), quietControl()]);
}
