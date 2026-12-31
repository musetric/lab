import { button, labelEditor, marker, tag } from './comment-fields.js';
import { captureMix, captureTime, recall } from './context.js';
import { el } from './dom.js';
import { fitToText, growingField } from './growing.js';

function mark({ start, end }, time) {
  const node = el('i', { class: 'comment-mark' });
  node.style.left = 100 * (time.start - start) / (end - start) + '%';
  node.style.width = 100 * ((time.end ?? time.start) - time.start) / (end - start) + '%';
  return node;
}

function emptyNote(question) {
  return { id: crypto.randomUUID(), text: '', labels: [], question, markers: [] };
}

export function attachComments(item, { view, player, tabs }, questions) {
  const { answers } = questions;
  const key = 'comments:' + item.id;
  const notes = JSON.parse(answers.get(key) || '[]');
  const value = el('textarea', { hidden: true, 'data-pid': key });
  const list = el('div', { class: 'comment-list', role: 'list', 'aria-label': 'Comments' });
  const marks = el('div');
  player?.timeline.grid.append(marks);
  const loud = document.querySelector('.loud input');
  const lift = document.querySelector('.lift input');
  const removed = [];
  const fields = new Map(item.questions.map((field) => [field.id, field]));
  const previous = new Map();
  for (const field of item.questions) {
    const pid = field.id + '.note';
    if (!field.comment || !answers.text(pid)) continue;
    const note = { ...emptyNote(field.id), text: answers.get(pid) };
    previous.set(note, pid);
    notes.push(note);
    questions.add({ item: item.id, qid: pid, text: field.text, n: '+', optional: true, number: el('span'), parts: [{ pid, label: 'comment' }] });
  }
  const undo = button('Undo', 'Undo removal', () => {
    removed.pop()();
    list.hidden = false;
    draw();
    save();
  });
  const toggle = button('', 'Toggle comments', () => {
    list.hidden = !list.hidden;
    refresh();
  });
  const tools = el('div', { class: 'comment-tools' });
  if (!answers.readOnly) {
    tools.append(button('+ Comment', 'Add comment', () => add(null)));
    for (const node of view.querySelectorAll('.qt[data-field]')) {
      const field = fields.get(node.dataset.field);
      const plus = button('+', 'Comment on ' + field.text, () => add(field.id));
      plus.classList.add('question-comment');
      node.prepend(plus);
    }
  }
  tools.append(toggle, undo);
  view.append(el('div', { class: 'comments', hidden: answers.readOnly && !notes.length }, [tools, list, value]));
  questions.add({
    item: item.id, qid: key, text: 'Comments', n: '+', optional: true, number: el('span'),
    parts: [{ pid: key, label: '' }]
  });

  function snapshot(kind) {
    return {
      time: kind === 'mix' ? null : captureTime(item, player),
      mix: kind === 'time' ? null : captureMix(item, player, Number(loud.value), lift.checked),
      tab: tabs?.tabs[tabs.at].name ?? null
    };
  }

  function restore(entry) {
    if (tabs) tabs.show(tabs.tabs.findIndex((tab, index) => index > 0 && tab.name === entry.tab));
    recall(item, player, entry);
    if (entry.mix) {
      loud.value = String(entry.mix.loudness_db);
      loud.dispatchEvent(new Event('input'));
      lift.checked = entry.mix.lift;
      lift.dispatchEvent(new Event('change'));
    }
  }

  function add(question) {
    const note = emptyNote(question);
    notes.push(note);
    list.hidden = false;
    const row = render(note);
    list.append(row);
    refresh();
    row.querySelector('textarea').focus({ preventScroll: true });
    row.scrollIntoView({ block: 'nearest' });
  }

  function refresh() {
    undo.hidden = !removed.length;
    toggle.hidden = !notes.length;
    toggle.textContent = (list.hidden ? 'Show ' : 'Hide ') + notes.length;
    toggle.setAttribute('aria-expanded', String(!list.hidden));
    if (player) {
      const timed = notes.flatMap((note) => note.markers).filter((entry) => entry.time);
      marks.replaceChildren(...timed.map((entry) => mark(item.bounds, entry.time)));
    }
  }

  function save() {
    const filled = notes.filter((note) => note.text.trim() || note.labels.length || note.markers.length);
    for (const [note, pid] of previous) {
      if (filled.includes(note) && !note.labels.length && !note.markers.length && note.text === answers.get(pid)) continue;
      answers.write(pid, '');
      previous.delete(note);
    }
    const current = filled.filter((note) => !previous.has(note));
    value.value = current.length ? JSON.stringify(current) : '';
    value.dispatchEvent(new Event('input', { bubbles: true }));
    refresh();
  }

  function remove(array, entry) {
    const index = array.indexOf(entry);
    removed.push(() => array.splice(index, 0, entry));
    array.splice(index, 1);
    draw();
    save();
  }

  function anchors(note) {
    const box = el('div', { class: 'comment-anchors' });
    const chips = el('div', { class: 'comment-chips' });
    function change(entry, key) {
      const before = entry[key];
      if (before && !(entry.time && entry.mix)) {
        remove(note.markers, entry);
        return;
      }
      if (before) removed.push(() => { entry[key] = before; });
      entry[key] = before ? null : snapshot(key)[key];
      update();
      save();
    }
    function update() {
      chips.replaceChildren(...note.markers.map((entry) => marker(
        item, entry, () => restore(entry), !answers.readOnly && ((key) => change(entry, key))
      )));
    }
    function attach(kind) {
      note.markers.push(snapshot(kind));
      update();
      save();
    }
    if (!answers.readOnly) box.append(
      button('+ Time', 'Add point or loop', () => attach('time')),
      button('+ Mix', 'Add mix', () => attach('mix')),
      button('+ Both', 'Add time and mix together', () => attach('both'))
    );
    box.append(chips);
    update();
    return box;
  }

  function render(note) {
    const field = growingField({ 'aria-label': 'Free comment', placeholder: 'Comment', readonly: answers.readOnly, autocomplete: 'off' });
    const input = field.querySelector('textarea');
    input.value = note.text;
    fitToText(input);
    input.addEventListener('input', () => {
      note.text = input.value;
      fitToText(input);
      save();
    });
    const question = fields.get(note.question);
    const context = el('div', { class: 'comment-context' }, [
      question?.tab && tag(question.tab), tag(question?.text ?? (player ? 'Track' : 'Item')),
      labelEditor(note, answers.readOnly, save)
    ]);
    return el('div', { class: 'comment-row', role: 'listitem' }, [
      context, field, !answers.readOnly && button('×', 'Remove comment', () => remove(notes, note)),
      player && anchors(note)
    ]);
  }

  function draw() {
    list.replaceChildren(...notes.map(render));
    refresh();
  }
  draw();
}
