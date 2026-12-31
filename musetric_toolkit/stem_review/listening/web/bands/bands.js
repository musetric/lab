import { AnswerStore } from './answers.js';
import { el } from './dom.js';
import { loudnessControl } from './loudness.js';
import { Player } from './player.js';
import { loadRound } from './round.js';
import { clock } from './time.js';

const STEP_SECONDS = 2;
const BEFORE_PRESS = 3;
const AFTER_PRESS = 2;
const SAME_PRESS = 0.3;
const NO_PICTURE = { load: () => Promise.resolve(false), release: () => undefined, paint: () => false };

class Sound extends Player {
  constructor(id, params) {
    super(id, params);
    this.spectrogram = NO_PICTURE;
    this.gone = el('div', { class: 'gone' });
    this.line = el('div', { class: 'line', title: 'Click: go there' }, [this.gone]);
    this.line.addEventListener('click', (event) => {
      const box = this.line.getBoundingClientRect();
      this.seek((event.clientX - box.left) / box.width * this.dur());
    });
  }

  hear(time) {
    if (this.playing) this.seek(time);
    else this.start(this.reachable(time));
  }

  draw(time) {
    super.draw(time);
    if (this.gone) this.gone.style.width = Math.min(100, time / this.dur() * 100) + '%';
  }

  render() {
    this.playButton.className = 'btn';
    this.playButton.textContent = this.playing ? '❚❚ Pause' : '▶ Play';
    this.playButton.setAttribute('aria-pressed', this.playing ? 'true' : 'false');
  }
}

function seconds(text) {
  return [...text.matchAll(/(\d+):(\d\d(?:\.\d)?)/g)].map((found) => Number(found[1]) * 60 + Number(found[2]));
}

function button(label, press, attributes) {
  const made = el('button', { type: 'button', class: 'btn', ...attributes }, [label]);
  made.addEventListener('click', () => {
    made.blur();
    press();
  });
  return made;
}

function choice(pid, options, answers, changed) {
  const inputs = options.map((option) => {
    const input = el('input', { type: 'radio', name: pid, value: option });
    input.checked = answers.get(pid) === option;
    input.addEventListener('click', () => {
      if (answers.get(pid) !== option) return;
      input.checked = false;
      answers.choose(pid, '');
      changed();
    });
    input.addEventListener('change', () => {
      answers.choose(pid, option);
      input.blur();
      changed();
    });
    return el('label', null, [input, el('span', { text: option })]);
  });
  return el('div', { class: 'row' }, [el('div', { class: 'seg', role: 'radiogroup' }, inputs)]);
}

function textField(pid, part, answers) {
  const input = el('input', { type: 'text', placeholder: part.label, 'aria-label': part.label, autocomplete: 'off', spellcheck: 'false' });
  input.value = answers.get(pid) ?? '';
  input.addEventListener('input', () => answers.write(pid, input.value));
  return el('div', { class: 'row' }, [input]);
}

class Places {
  constructor(pid, part, player, answers) {
    this.pid = pid;
    this.part = part;
    this.player = player;
    this.answers = answers;
    this.times = seconds(answers.get(pid) ?? '');
    this.bars = [];
    this.list = el('div', { class: 'list' });
    this.element = el('div', null, [el('p', { text: part.how }), button(part.label, () => this.press(), { class: 'btn press' }), this.list]);
  }

  press() {
    const time = Math.round(this.player.time() * 10) / 10;
    if (!this.times.some((one) => Math.abs(one - time) < SAME_PRESS)) this.times.push(time);
    this.times.sort((one, other) => one - other);
    this.store();
  }

  remove(time) {
    this.times = this.times.filter((one) => one !== time);
    this.store();
  }

  store() {
    this.answers.choose(this.pid, this.times.map((time) => clock(time, true)).join('; '));
    this.show(true);
  }

  show(open) {
    this.bars.forEach((bar) => bar.remove());
    this.bars = (open ? this.times : []).map((time) => {
      const [from, to] = [Math.max(0, time - BEFORE_PRESS), Math.min(this.player.dur(), time + AFTER_PRESS)];
      return el('div', { class: 'marked', style: `left:${from / this.player.dur() * 100}%;width:${(to - from) / this.player.dur() * 100}%` });
    });
    this.player.line.append(...this.bars);
    this.list.replaceChildren(...(this.times.length ? this.times.map((time) => el('span', { class: 'place' }, [
      button('▶ ' + clock(time, true), () => this.player.hear(time - BEFORE_PRESS), { title: 'Hear this place again' }),
      button('✕', () => this.remove(time), { title: 'Take it away', 'aria-label': 'take away ' + clock(time, true) })
    ])) : [el('span', { class: 'none', text: 'Nothing marked yet.' })]));
  }
}

class Question {
  constructor(question, options, player, answers, changed) {
    this.answers = answers;
    this.optional = question.optional;
    this.opens = question.opens;
    this.pids = question.parts.map((part, index) => question.id + '.' + index);
    this.kept = null;
    this.places = null;
    this.needed = [];
    const inside = [];
    const shown = [];
    question.parts.forEach((part, index) => {
      const pid = this.pids[index];
      const into = this.opens && index > 0 ? inside : shown;
      if (part.kind === 'places') {
        this.places = new Places(pid, part, player, answers);
        into.push(this.places.element);
      } else if (part.kind === 'radio') {
        if (part.label) into.push(el('p', { text: part.label }));
        into.push(choice(pid, options[part.options], answers, changed));
        if (index > 0) this.needed.push(pid);
      } else {
        into.push(textField(pid, part, answers));
      }
    });
    this.panel = this.opens ? el('div', { class: 'places', hidden: true }, inside) : null;
    this.view = el('div', { class: 'question' }, [el('p', { class: 'asked', text: question.text }), question.purpose ? el('p', { class: 'purpose', text: question.purpose }) : null, shown, this.panel]);
    this.open = this.opens !== undefined && answers.get(this.pids[0]) === this.opens;
    this.show();
  }

  show() {
    if (!this.panel) return;
    this.panel.hidden = !this.open;
    this.places.show(this.open);
  }

  refresh() {
    const open = this.opens !== undefined && this.answers.get(this.pids[0]) === this.opens;
    if (open === this.open) return;
    this.open = open;
    const under = this.pids.slice(1);
    if (open) {
      for (const [pid, value] of this.kept ?? []) this.answers.choose(pid, value);
    } else {
      this.kept = under.map((pid) => [pid, this.answers.get(pid) ?? '']);
      for (const pid of under) this.answers.choose(pid, '');
    }
    this.show();
  }

  any() {
    return this.pids.some((pid) => this.answers.text(pid) !== '');
  }

  done() {
    if (this.optional) return true;
    return this.answers.text(this.pids[0]) !== '' && (!this.open || this.needed.every((pid) => this.answers.text(pid) !== ''));
  }
}

class Band {
  constructor(item, round, answers, changed) {
    this.id = item.id;
    this.answers = answers;
    this.player = new Sound(item.id, round.spectrogram);
    const audio = el('div', { hidden: true }, item.tracks.map((track) => this.player.addTrack(track)));
    this.player.applyMix();
    this.player.draw(0);
    this.questions = item.questions.map((question) => new Question(question, round.meta.options, this.player, answers, () => {
      this.refresh();
      changed();
    }));
    this.next = button('Next band →', () => undefined, { class: 'btn next' });
    this.left = el('span', { class: 'left' });
    this.view = el('section', { 'data-item': item.id, hidden: true }, [
      el('p', { class: 'why', text: item.why }),
      item.hear.map((text) => el('p', { text })),
      el('div', { class: 'sound' }, [
        el('div', { class: 'buttons' }, [this.player.playButton, button('From the start', () => this.player.seek(0), { class: 'btn small' })]),
        el('div', { class: 'timed' }, [this.player.line, this.player.timeLabel])
      ]),
      this.questions.map((question) => question.view),
      el('div', null, [this.next, this.left]),
      el('p', { class: 'stop', text: 'You may leave a band out or stop anywhere. Every answer counts by itself. Click an answer again to take it back.' }),
      el('p', { class: 'source' }, [item.title + ' by ' + item.artist + ', ' + item.license + ', ', el('a', { href: item.url, target: '_blank', rel: 'noreferrer', text: 'its page' })]),
      audio
    ]);
    this.refresh();
  }

  refresh() {
    let reached = true;
    for (const question of this.questions) {
      question.refresh();
      question.view.hidden = !reached && !question.any();
      reached = reached && question.done();
    }
    this.left.textContent = reached ? 'All answered' : '';
    this.left.classList.toggle('done', reached);
  }

  state() {
    if (this.questions.every((question) => question.done())) return 'answered';
    return this.questions.some((question) => question.any()) ? 'partial' : '';
  }
}

async function main() {
  const answers = new AnswerStore(document.getElementById('saved'));
  const [round] = await Promise.all([loadRound(), answers.load()]);
  if (!answers.count()) answers.show('', '');
  document.getElementById('loudness').append(loudnessControl());
  const steps = document.getElementById('steps');
  const list = document.getElementById('items');
  let current = null;
  let bands = [];
  const mark = () => {
    for (const band of bands) for (const name of ['answered', 'partial']) band.step.classList.toggle(name, band.state() === name);
  };
  const go = (band) => {
    if (current) {
      current.player.close();
      current.view.hidden = true;
      current.step.classList.remove('current');
    }
    current = band;
    band.view.hidden = false;
    band.step.classList.add('current');
    band.player.open();
    window.scrollTo(0, 0);
  };
  bands = round.items.map((item, index) => {
    const band = new Band(item, round, answers, mark);
    band.step = button(String(index + 1), () => go(band));
    steps.append(band.step);
    list.append(band.view);
    return band;
  });
  bands.forEach((band, index) => {
    if (index + 1 === bands.length) band.next.remove();
    else band.next.addEventListener('click', () => go(bands[index + 1]));
  });
  mark();
  go(bands.find((band) => band.state() !== 'answered') ?? bands[0]);
  document.addEventListener('keydown', (event) => {
    if (event.target.type === 'text' || event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.code === 'Space') {
      event.preventDefault();
      current.player.toggle();
    } else if (event.code === 'ArrowLeft' || event.code === 'ArrowRight') {
      event.preventDefault();
      current.player.seek(current.player.time() + (event.code === 'ArrowLeft' ? -STEP_SECONDS : STEP_SECONDS));
    }
  });
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') answers.save();
  });
  window.addEventListener('pagehide', () => answers.flush());
  window.addEventListener('beforeunload', (event) => {
    if (answers.unsaved()) event.preventDefault();
  });
  window.listening = {
    go: (id) => go(bands.find((band) => band.id === id)),
    current: () => current.id,
    players: Object.fromEntries(bands.map((band) => [band.id, band.player])),
    answers: () => answers.values
  };
}

main();
