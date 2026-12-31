import { el } from './dom.js';

function button(text, run, title = text) {
  const control = el('button', { type: 'button', class: 'btn', text, title });
  control.addEventListener('click', () => {
    control.blur();
    run();
  });
  return control;
}

export function eventsField(field, item, saved, connect) {
  const { start, end, rate } = item.bounds;
  const events = JSON.parse(saved || '[]');
  const value = el('textarea', { hidden: true, 'data-pid': field.id });
  const local = (frame) => (frame - start) / rate;
  const frame = (seconds) => start + Math.round(seconds * rate);
  const list = el('div', { class: 'occurrences' });
  const marks = el('div', { class: 'event-layer' });
  const message = el('span', { role: 'status', class: 'event-status' });
  const select = (label) => el('select', { 'aria-label': label }, field.options.map((name) => el('option', { text: name, value: name })));
  const kind = select(field.text + ' / new event');
  let player;
  let removed;
  const none = button('No events', () => save(value.value !== '[]'));
  const undo = button('Undo removal', () => {
    events.splice(removed.index, 0, removed.entry);
    undo.hidden = true;
    save();
    draw();
  });
  undo.hidden = true;

  function highlight() {
    marks.replaceChildren(...events.map((entry) => {
      const mark = el('i', { class: 'event-mark' });
      mark.style.left = 100 * (entry.start - start) / (end - start) + '%';
      mark.style.width = 100 * ((entry.end ?? entry.start) - entry.start) / (end - start) + '%';
      return mark;
    }));
    none.hidden = events.length > 0;
    none.setAttribute('aria-pressed', String(value.value === '[]'));
    none.textContent = value.value === '[]' ? 'No events · undo' : 'No events';
  }

  function save(empty = false) {
    value.value = events.length || empty ? JSON.stringify(events) : '';
    value.dispatchEvent(new Event('input', { bubbles: true }));
    message.textContent = '';
    highlight();
  }

  function editTime(entry, edge) {
    const title = (edge === 'start' ? 'Start' : 'End') + ' in seconds';
    const input = el('input', { type: 'number', step: 'any', 'aria-label': title, title });
    const reset = () => { input.value = (entry[edge] / rate).toFixed(6); };
    reset();
    input.addEventListener('change', () => {
      const at = Math.round(input.valueAsNumber * rate);
      const valid = edge === 'start' ? at >= start && at < (entry.end ?? end) : at > entry.start && at <= end;
      if (valid) {
        entry[edge] = at;
        save();
      } else message.textContent = 'Outside this excerpt or reversed. Kept the previous time.';
      reset();
    });
    return input;
  }

  function row(entry, index) {
    const label = select('Event ' + (index + 1));
    label.value = entry.label;
    label.addEventListener('change', () => {
      entry.label = label.value;
      save();
    });
    const note = el('input', { type: 'text', placeholder: 'What you hear', 'aria-label': 'Comment on event ' + (index + 1), value: entry.note });
    note.addEventListener('input', () => {
      entry.note = note.value;
      save();
    });
    const layers = entry.layers.map((key) => item.parts.find((part) => part.file === key).name);
    const jump = () => {
      if (player.loop.range) player.loop.toggle();
      player.seek(local(entry.start));
    };
    return el('div', { class: 'occurrence' }, [
      button('Go', jump, 'Jump to this event'),
      el('span', { class: 'event-source', title: 'Active when marked', text: layers.join(' + ') || 'Muted' }),
      label, editTime(entry, 'start'),
      entry.end === null ? el('span', { text: 'Point' }) : ['–', editTime(entry, 'end'),
        button('Loop', () => {
          const range = { start: local(entry.start), end: local(entry.end) };
          if (range.end - range.start < player.loop.minimum - 1e-9) message.textContent = 'Loop needs at least 10 ms.';
          else player.loop.change(range);
        }, 'Set the loop to this event')],
      note,
      button('Remove', () => {
        removed = { entry, index };
        events.splice(index, 1);
        save();
        draw();
        undo.hidden = false;
      })
    ]);
  }

  function draw() {
    list.replaceChildren(...events.map(row));
    highlight();
  }

  function add(range) {
    if (range === null) {
      message.textContent = 'Turn on Loop next to Play and drag its handles.';
      return;
    }
    const from = range ? frame(range.start) : Math.min(end - 1, frame(player.time()));
    const layers = player.layered && player.allOn ? [player.tracks[0].key] : player.tracks.filter((track) => track.audible).map((track) => track.key);
    events.push({ id: crypto.randomUUID(), layers, label: kind.value, start: from, end: range ? frame(range.end) : null, note: '' });
    save();
    draw();
    list.lastElementChild.scrollIntoView({ block: 'nearest' });
  }

  connect((current) => {
    player = current;
    player.timeline.grid.append(marks);
    draw();
  });
  value.value = saved || '';
  return el('div', { class: 'events' }, [
    value,
    el('div', { class: 'event-actions' }, [
      kind, button('Add point', () => add(), 'Mark the playhead'), button('Add loop range', () => add(player.loop.range)),
      none, undo, message
    ]),
    list
  ]);
}
