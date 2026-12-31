import { el, rich } from './dom.js';
import { eventsField } from './events.js';
import { Questions as SharedQuestions } from './questions-plain.js';
import { ticksField } from './ticks.js';

function rating(field, saved) {
  const value = el('textarea', { hidden: true, 'data-pid': field.id });
  const buttons = [];
  for (let n = field.min; n <= field.max; n++) {
    const button = el('button', { type: 'button', class: 'tg', text: String(n), 'aria-pressed': String(saved === String(n)) });
    button.addEventListener('click', () => {
      value.value = value.value === String(n) ? '' : String(n);
      for (const one of buttons) one.setAttribute('aria-pressed', String(one.textContent === value.value));
      value.dispatchEvent(new Event('input', { bubbles: true }));
    });
    buttons.push(button);
  }
  return el('div', { class: 'rating', role: 'group', 'aria-label': field.text }, [value, buttons]);
}

function numerical(field) {
  const control = el('input', { type: 'number', step: 'any', min: field.min, max: field.max, 'aria-label': field.text, 'data-pid': field.id, placeholder: field.min + ' to ' + field.max });
  control.addEventListener('change', () => {
    if (!control.validity.valid) control.reportValidity();
  });
  return control;
}

export class Questions extends SharedQuestions {
  index = new Map();

  add(record) {
    if (!this.index.has(record.item)) this.index.set(record.item, []);
    this.index.get(record.item).push(record);
    return super.add(record);
  }

  ofItem(id) {
    return this.index.get(id) ?? [];
  }

  begin(item) {
    this.item = item;
    this.bindings = [];
  }

  connect(player) {
    for (const bind of this.bindings) bind(player);
    this.bindings = [];
  }

  control(field) {
    const attrs = { 'aria-label': field.text, 'data-pid': field.id };
    const saved = this.answers.get(field.id);
    switch (field.kind) {
      case 'choice':
        return el('select', attrs, [el('option', { value: '', text: 'Choose' }), field.options.map((option) => el('option', { text: option, value: option }))]);
      case 'multi':
        return ticksField(field.id, field.options, field.text);
      case 'rating':
        return rating(field, saved);
      case 'number':
        return numerical(field);
      case 'events':
        return eventsField(field, this.item, saved, (bind) => this.bindings.push(bind));
      case 'text':
        return this.textField(field.id, { ...field, lines: field.lines ?? 2 });
      default:
        throw new Error('Unknown field ' + field.kind);
    }
  }

  row(itemId, field, n, seek) {
    const parts = [{ pid: field.id, label: '', optional: false }];
    const controls = el('div', { class: 'qc' }, [this.control(field)]);
    if (field.comment) {
      const pid = field.id + '.note';
      parts.push({ pid, label: 'comment', optional: true });
      controls.append(this.textField(pid, { label: 'Comment', optional: true, lines: 2 }));
    }
    const number = el('div', { class: 'qn', text: n + '.' });
    this.add({ item: itemId, qid: field.id, text: field.text, optional: field.optional, n, number, parts });
    let repeat;
    if (field.at.length === 2 && field.at[1] - field.at[0] >= 0.01) {
      repeat = el('button', { type: 'button', class: 'at', text: 'Loop range', title: 'Repeat between the two marked times' });
      this.bindings.push((player) => repeat.addEventListener('click', () => {
        player.loop.change({ start: field.at[0], end: field.at[1] });
        repeat.blur();
      }));
    }
    const focus = field.track && el('button', { type: 'button', class: 'at', text: 'Isolate', title: 'Hear this track only' });
    if (focus) this.bindings.push((player) => focus.addEventListener('click', () => {
      player.isolate(field.track);
      focus.blur();
    }));
    return [number, el('div', { class: 'qt' }, [
      rich(field.text), focus, field.optional && el('span', { class: 'opt', text: ' · optional' }),
      this.jumps(field.at, seek), repeat, field.help && el('div', { class: 'qmore' }, rich(field.help))
    ]), controls];
  }
}
