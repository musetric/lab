import { AnswerStore } from './answers.js';
import { marksSign } from './by-eye.js';
import { el, plain } from './dom.js';
import { fitToText } from './growing.js';
import { labelOf, renderItem } from './items.js';
import { loudnessControl } from './loudness.js';
import { Questions } from './questions.js';
import { loadRound, RoundError } from './round.js';
import { summaryText } from './summary.js';
import { closeTicks, showTicks } from './ticks.js';

const SEEK_STEP_SECONDS = 2;

const panel = document.getElementById('panel');
const nav = document.getElementById('nav');
const totalLabel = document.getElementById('total');
const overlay = document.getElementById('summary');
const summaryBox = document.getElementById('summaryText');
const summaryHint = document.getElementById('summaryHint');

function fatal(message) {
  panel.replaceChildren(el('p', { class: 'empty', text: message }));
}

function isTyping(node) {
  return !!node && (node.tagName === 'TEXTAREA' || (node.tagName === 'INPUT' && node.type === 'text'));
}

function isTicks(node) {
  return node.type === 'hidden';
}

function showValue(node) {
  if (isTicks(node)) {
    showTicks(node);
    return;
  }
  node.classList.toggle('answered', node.value.trim() !== '');
  fitToText(node);
}

async function main() {
  const answers = new AnswerStore(document.getElementById('saved'));
  let round;
  try {
    [round] = await Promise.all([loadRound(), answers.load()]);
  } catch (error) {
    fatal(error instanceof RoundError ? error.message : 'The page could not load its data: ' + error.message);
    answers.show('answers not loaded', 'err');
    return;
  }

  document.getElementById('loudness').append(loudnessControl());
  const questions = new Questions(round.meta, answers);
  const items = [];
  const byId = new Map();
  let current = null;
  let group;

  document.title = round.meta.title;

  for (const item of round.items) {
    const built = renderItem(item, round, questions);
    const dot = el('span', { class: 'dot' });
    const count = el('span', { class: 'cnt' });
    const button = el('button', { type: 'button', class: 'nav-item', title: item.artist + ' — ' + plain(item.title) + ' · ' + item.role },
      [dot, el('span', { class: 'nid', text: item.id }), labelOf(item), marksSign(item.byEye), count]);
    button.addEventListener('click', () => {
      go(item.id);
      button.blur();
    });
    if (item.group && item.group !== group) nav.appendChild(el('div', { class: 'nav-hint', text: item.group }));
    group = item.group;
    nav.appendChild(button);
    panel.appendChild(built.view);
    const record = { id: item.id, data: item, view: built.view, progress: built.progress, player: built.player, tabs: built.tabs, together: built.together, button, dot, count };
    items.push(record);
    byId.set(item.id, record);
  }
  nav.appendChild(el('div', { class: 'nav-sep' }));
  nav.appendChild(el('div', { class: 'nav-hint' }, [
    'Sets are the parts of one song, clips are single excerpts. ', el('kbd', { text: '↑' }), el('kbd', { text: '↓' }), ' next item.'
  ]));

  function go(id) {
    const record = byId.get(id);
    if (!record || record === current) return;
    closeTicks();
    if (current) {
      current.player?.close();
      current.view.hidden = true;
      current.button.classList.remove('current');
      current.button.removeAttribute('aria-current');
    }
    current = record;
    record.view.hidden = false;
    record.button.classList.add('current');
    record.button.setAttribute('aria-current', 'true');
    record.button.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    record.player?.open();
    panel.scrollTop = 0;
    if (location.hash.slice(1) !== id) history.replaceState(null, '', '#' + id);
  }

  function step(delta) {
    const index = items.indexOf(current);
    for (let i = index + delta; i >= 0 && i < items.length; i += delta) {
      if (!items[i].button.hidden) return go(items[i].id);
    }
  }

  function applyAnswers() {
    for (const node of document.querySelectorAll('[data-pid]')) {
      const value = answers.get(node.getAttribute('data-pid'));
      node.value = typeof value === 'string' ? value : '';
      showValue(node);
    }
  }

  function refresh() {
    let total = 0;
    let done = 0;
    let complete = 0;
    const labels = new Map();
    for (const record of items) {
      const stats = questions.stats(record.id);
      total += stats.total;
      done += stats.done;
      if (stats.done === stats.total) complete++;
      const label = record.data.label;
      if (label && stats.total) {
        const [ready, all] = labels.get(label) ?? [0, 0];
        labels.set(label, [ready + (stats.done === stats.total ? 1 : 0), all + 1]);
      }
      const state = stats.done === stats.total ? 'done' : (stats.done > 0 || stats.any) ? 'partial' : '';
      record.dot.className = 'dot ' + state;
      record.count.textContent = stats.done + '/' + stats.total;
      record.progress.className = 'prog ' + state;
      record.progress.textContent = 'answered ' + stats.done + ' of ' + stats.total;
      record.tabs?.refresh(questions);
    }
    for (const question of questions.list) question.number.classList.toggle('ok', questions.answered(question));
    totalLabel.textContent = 'items ' + complete + ' of ' + items.length;
    totalLabel.title = ['answers ' + done + ' of ' + total, ...[...labels].map(([label, [ready, all]]) => label + ' ' + ready + ' of ' + all)].join('\n');
  }

  function onEdit(event) {
    const node = event.target;
    const pid = node && node.getAttribute && node.getAttribute('data-pid');
    if (!pid) return;
    if (node.type === 'number' && !node.validity.valid) return;
    const value = node.value;
    const before = answers.get(pid);
    if (value === '' ? before === undefined : before === value) return;
    if (isTicks(node)) answers.choose(pid, value);
    else answers.write(pid, value);
    showValue(node);
    refresh();
  }

  panel.addEventListener('input', onEdit);
  panel.addEventListener('change', onEdit);

  function openSummary() {
    summaryBox.value = summaryText(round, items, questions, answers);
    summaryHint.textContent = !answers.unsaved() ? 'Current answers' : 'These answers could not all be saved to ' + answers.file + '. Copy the text to keep them.';
    overlay.hidden = false;
    summaryBox.focus();
    summaryBox.select();
  }

  function closeSummary() {
    overlay.hidden = true;
  }

  document.getElementById('export').addEventListener('click', openSummary);
  document.getElementById('summaryClose').addEventListener('click', closeSummary);
  overlay.addEventListener('click', (event) => {
    if (event.target === overlay) closeSummary();
  });

  document.addEventListener('keydown', (event) => {
    const target = event.target;
    if (!overlay.hidden) {
      if (event.key === 'Escape') closeSummary();
      return;
    }
    if (isTyping(target) || target.matches?.('select, input[type=number], input[type=search]')) {
      if (event.key === 'Escape') target.blur();
      return;
    }
    if (event.ctrlKey || event.metaKey || event.altKey || !current) return;
    if (target && target.tagName === 'AUDIO') return;
    const player = current.player;
    if (!player && !['ArrowUp', 'ArrowDown', 'KeyQ', 'KeyE'].includes(event.code)) return;
    const digit = /^(?:Digit|Numpad)([0-9])$/.exec(event.code);
    if (digit) {
      event.preventDefault();
      const number = Number(digit[1]);
      if (number === 0) player.clearSolo();
      else if (event.shiftKey) player.toggleOn(number - 1);
      else player.toggleSolo(number - 1);
      return;
    }
    switch (event.code) {
      case 'Space':
        event.preventDefault();
        if (target && target !== document.body && target.blur) target.blur();
        player.toggle();
        break;
      case 'ArrowLeft':
      case 'ArrowRight':
        event.preventDefault();
        player.seek(player.time() + (event.code === 'ArrowLeft' ? -SEEK_STEP_SECONDS : SEEK_STEP_SECONDS));
        break;
      case 'ArrowUp':
      case 'ArrowDown':
        event.preventDefault();
        if (target && target !== document.body && target.blur) target.blur();
        step(event.code === 'ArrowUp' ? -1 : 1);
        break;
      case 'KeyQ':
      case 'KeyE':
        event.preventDefault();
        current.tabs?.step(event.code === 'KeyQ' ? -1 : 1);
        break;
      case 'KeyV':
        current.together?.flip();
        break;
      case 'KeyW':
        player.timeline.showWhole();
        break;
      case 'Escape':
        if (target && target.blur) target.blur();
        break;
      default:
        break;
    }
  });

  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') answers.save();
  });
  window.addEventListener('pagehide', () => answers.flush());
  window.addEventListener('beforeunload', (event) => {
    if (answers.unsaved()) event.preventDefault();
  });
  window.addEventListener('hashchange', () => {
    const id = decodeURIComponent(location.hash.slice(1));
    if (byId.has(id)) go(id);
  });

  applyAnswers();
  if (answers.readOnly) {
    for (const node of panel.querySelectorAll('.qc input, .qc select, .qc textarea, .qc button, .tanswers input, .tanswers textarea, .tanswers button')) node.disabled = true;
    answers.show('Read only', '');
  }
  refresh();
  const first = byId.get(decodeURIComponent(location.hash.slice(1))) || items[0];
  go(first.id);

  window.listening = {
    go,
    current: () => current && current.id,
    players: Object.fromEntries(items.map((record) => [record.id, record.player])),
    answers: () => answers.values,
    store: answers
  };
}

main();
