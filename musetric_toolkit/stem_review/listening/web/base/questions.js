import { el, plain, rich } from './dom.js';
import { growingField } from './growing.js';
import { ticksField } from './ticks.js';
import { clock } from './time.js';

export class Questions {
  constructor(meta, answers) {
    this.meta = meta;
    this.answers = answers;
    this.list = [];
  }

  add(question) {
    this.list.push(question);
    return question;
  }

  ofItem(itemId) {
    return this.list.filter((question) => question.item === itemId);
  }

  options(ref) {
    const options = typeof ref === 'string' ? this.meta.options[ref] : ref;
    if (!options) throw new Error('unknown option list ' + ref);
    return options;
  }

  answered(question) {
    const required = question.parts.filter((part) => !part.optional);
    const given = (part) => this.answers.text(part.pid) !== '';
    if (question.each) return required.every(given);
    return (required.length ? required : question.parts).some(given);
  }

  stats(itemId) {
    const questions = this.ofItem(itemId);
    const required = questions.filter((question) => !question.optional);
    const missing = required.filter((question) => !this.answered(question)).map((question) => question.n);
    const any = questions.some((question) => question.parts.some((part) => this.answers.text(part.pid) !== ''));
    return { total: required.length, done: required.length - missing.length, missing, any };
  }

  choice(pid, part, question, record) {
    const label = part.label || plain(question.text);
    const ticks = ticksField(pid, this.options(part.options), label, part.guess && 'our guess: ' + part.guess);
    if (!part.note && !part.label) return ticks;
    const line = el('div', { class: 'place' }, [part.label ? el('span', { class: 'plabel', title: part.label, text: part.label }) : null, ticks]);
    if (part.note) {
      const note = pid + '.note';
      record.parts.push({ pid: note, label: 'comment', optional: true });
      line.append(growingField({ 'data-pid': note, placeholder: 'comment', autocomplete: 'off', spellcheck: 'false', 'aria-label': label + ': comment' }));
    }
    return line;
  }

  textField(pid, part) {
    if (part.kind === 'notes') {
      return growingField({ 'data-pid': pid, placeholder: 'notes, anything about the excerpt', spellcheck: 'false', 'aria-label': 'Notes' }, part.lines);
    }
    let placeholder = (part.label || '') + (part.placeholder ? (part.label ? ': ' : '') + part.placeholder : '');
    if (part.optional) placeholder += ' (optional)';
    return growingField({ 'data-pid': pid, placeholder, title: part.label || null, autocomplete: 'off', spellcheck: 'false', 'aria-label': part.label || 'answer' }, part.lines);
  }

  jumps(times, seek) {
    return times.map((time) => {
      const button = el('button', { type: 'button', class: 'at', title: 'Go to ' + clock(time) }, [clock(time)]);
      button.addEventListener('click', () => seek(time));
      return button;
    });
  }

  row(itemId, question, n, seek) {
    const record = { qid: question.id, item: itemId, n, text: plain(question.text), optional: !!question.optional, each: !!question.each, parts: [] };
    const controls = el('div', { class: 'qc' });
    question.parts.forEach((part, index) => {
      const pid = question.id + '.' + index;
      record.parts.push({ pid, label: part.label || '', optional: !!part.optional });
      const isChoice = part.kind === 'radio' || part.kind === 'choice';
      controls.appendChild(isChoice ? this.choice(pid, part, question, record) : this.textField(pid, part));
    });
    record.number = el('div', { class: question.each ? 'qn upper' : 'qn', text: n + '.' });
    this.add(record);
    return [record.number, el('div', { class: question.each ? 'qt upper' : 'qt' }, [rich(question.text), question.optional ? el('span', { class: 'opt', text: ' · optional' }) : null, this.jumps(question.at ?? [], seek), question.more ? el('div', { class: 'qmore' }, rich(question.more)) : null]), controls];
  }
}
