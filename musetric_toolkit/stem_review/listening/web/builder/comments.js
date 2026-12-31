import { button, labelEditor, marker } from './comment-fields.js';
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
  const marks = el('div');
  player?.timeline.grid.append(marks);
  const loud = document.querySelector('.loud input');
  const lift = document.querySelector('.lift input');
  const previous = new Map();
  const fields = new Map(item.questions.map((field) => [field.id, field]));
  const lists = new Map();
  for (const field of item.questions) {
    const pid = field.id + '.note';
    if (!field.comment || !answers.text(pid)) continue;
    const note = { ...emptyNote(field.id), text: answers.get(pid) };
    previous.set(note, pid);
    notes.push(note);
    questions.add({ item: item.id, qid: pid, text: field.text, n: '+', optional: true, number: el('span'), parts: [{ pid, label: 'comment' }] });
  }
  questions.add({
    item: item.id, qid: key, text: 'Comments', n: '+', optional: true, number: el('span'),
    parts: [{ pid: key, label: '' }]
  });
  view.append(value);
  mount(null, tabs.comments.content);
  for (const node of view.querySelectorAll('.qt[data-field]')) {
    const container = el('div', { class: 'comments', hidden: true });
    node.nextElementSibling.after(container);
    mount(node.dataset.field, container, node);
  }
  for (const note of notes) lists.get(note.question).append(render(note));
  refresh();

  function mount(question, container, heading) {
    const title = heading ? 'Comment on ' + fields.get(question).text : 'Add comment';
    const list = el('div', { class: 'comment-list', role: 'list', 'aria-label': heading ? title : 'Comments' });
    lists.set(question, list);
    if (!answers.readOnly) {
      const add = button('+ Comment', title, () => {
        const note = emptyNote(question);
        notes.push(note);
        const row = render(note);
        list.append(row);
        refresh();
        row.querySelector('textarea').focus({ preventScroll: true });
        row.scrollIntoView({ block: 'nearest' });
      });
      add.classList.add('add-comment');
      (heading ?? container).prepend(add);
    }
    container.append(list);
  }

  function refresh() {
    for (const [question, list] of lists) {
      if (question) list.parentElement.hidden = !list.childElementCount;
    }
    const count = notes.filter((note) => !note.question).length;
    tabs.count.textContent = count ? String(count) : '';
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

  function restore(entry) {
    recall(item, player, entry);
    if (entry.mix) {
      loud.value = String(entry.mix.loudness_db);
      loud.dispatchEvent(new Event('input'));
      lift.checked = entry.mix.lift;
      lift.dispatchEvent(new Event('change'));
    }
  }

  function markers(note, field) {
    const chips = el('div', { class: 'comment-chips' });
    function remove(entry, part) {
      entry[part] = null;
      if (!entry.time && !entry.mix) note.markers.splice(note.markers.indexOf(entry), 1);
      draw();
      save();
    }
    function draw() {
      chips.replaceChildren(...note.markers.map((entry) => marker(
        item, entry, () => restore(entry), !answers.readOnly && ((part) => remove(entry, part))
      )));
    }
    if (!answers.readOnly) {
      const add = button('+ Marker', 'Add marker', (event) => {
        note.markers.push({
          time: event.altKey && !event.shiftKey ? null : captureTime(item, player),
          mix: event.shiftKey && !event.altKey ? null : captureMix(item, player, Number(loud.value), lift.checked),
          tab: item.questions[0].tab ? tabs.review.name : null
        });
        draw();
        save();
        chips.lastElementChild.scrollIntoView({ block: 'nearest' });
      });
      add.classList.add('add-marker');
      field.classList.add('with-marker');
      field.append(add);
    }
    draw();
    return chips;
  }

  function render(note) {
    const field = growingField({ 'aria-label': 'Comment', placeholder: 'Comment', readonly: answers.readOnly, autocomplete: 'off' });
    const input = field.querySelector('textarea');
    input.value = note.text;
    fitToText(input);
    input.addEventListener('input', () => {
      note.text = input.value;
      fitToText(input);
      save();
    });
    const row = el('div', { class: 'comment-row', role: 'listitem' }, [
      field, (!player || note.labels.length > 0) && labelEditor(note, answers.readOnly, save)
    ]);
    if (!answers.readOnly) {
      const remove = button('×', 'Remove comment', () => {
        const index = notes.indexOf(note);
        notes.splice(index, 1);
        const undo = button('Undo deletion', 'Undo deletion', () => {
          notes.splice(Math.min(index, notes.length), 0, note);
          undo.replaceWith(row);
          save();
        });
        if (note.text.trim() || note.labels.length || note.markers.length) row.replaceWith(undo);
        else row.remove();
        save();
      });
      remove.classList.add('remove-comment');
      row.append(remove);
    }
    if (player) row.append(markers(note, field));
    return row;
  }
}
