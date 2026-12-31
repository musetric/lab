import { AnswerStore } from './answers.js';
import { el } from './dom.js';
import { loudnessControl } from './loudness.js';
import { Player } from './player.js';
import { loadRound } from './round.js';
import { clock } from './time.js';

const STEP_SECONDS = 2;
const SPAN = /(\d+):(\d\d(?:\.\d)?)\s*(?:–|-|to)\s*(\d+):(\d\d(?:\.\d)?)/g;
const NO_PICTURE = { load: () => Promise.resolve(false), release: () => undefined, paint: () => false };

class Sound extends Player {
  constructor(id, params, asked) {
    super(id, params);
    this.spectrogram = NO_PICTURE;
    this.buttons = new Map();
    this.gone = el('div', { class: 'gone' });
    this.line = el('div', { class: 'line', title: 'Click: go there' }, [asked, this.gone]);
    this.line.addEventListener('click', (event) => {
      const box = this.line.getBoundingClientRect();
      this.seek((event.clientX - box.left) / box.width * this.dur());
    });
    this.heard = null;
  }

  choose(key) {
    this.heard = key;
    for (const track of this.tracks) track.solo = track.key === key;
    this.applyMix();
    this.render();
  }

  press(key) {
    if (this.playing && this.heard === key) {
      this.stop();
      return;
    }
    this.choose(key);
    if (!this.playing) this.start();
  }

  button(label, key, small) {
    const button = el('button', { type: 'button', class: small ? 'btn small' : 'btn', 'aria-pressed': 'false' });
    button.addEventListener('click', () => {
      button.blur();
      this.press(key);
    });
    this.buttons.set(key, { button, label });
    this.render();
    return button;
  }

  draw(time) {
    super.draw(time);
    if (this.gone) this.gone.style.width = Math.min(100, time / this.dur() * 100) + '%';
  }

  render() {
    super.render();
    for (const [key, { button, label }] of this.buttons ?? []) {
      const on = this.playing && this.heard === key;
      button.textContent = (on ? '❚❚ ' : '▶ ') + label;
      button.setAttribute('aria-pressed', on ? 'true' : 'false');
    }
  }
}

function spans(text) {
  return [...text.matchAll(SPAN)].map((found) => [Number(found[1]) * 60 + Number(found[2]), Number(found[3]) * 60 + Number(found[4])]);
}

class Marks {
  constructor(player) {
    this.player = player;
    this.fields = [];
  }

  bar(from, to, kind) {
    const [start, end] = [Math.min(from, to), Math.max(from, to)].map((time) => time / this.player.dur() * 100);
    return el('div', { class: kind, style: `left:${start}%;width:${end - start}%` });
  }

  draw() {
    this.player.line.querySelectorAll('.marked, .marking').forEach((bar) => bar.remove());
    for (const field of this.fields) {
      for (const [from, to] of spans(field.input.value)) this.player.line.append(this.bar(from, to, 'marked'));
      if (field.from !== null) this.player.line.append(this.bar(field.from, field.from, 'marking'));
    }
  }

  show(field) {
    field.button.textContent = 'Press when ' + field.what + (field.from === null ? ' begins' : ' ends (began ' + clock(field.from, true) + ')');
    field.button.setAttribute('aria-pressed', field.from === null ? 'false' : 'true');
    this.draw();
  }

  press(field) {
    const time = this.player.time();
    if (field.from === null) {
      field.from = time;
    } else {
      const [from, to] = [Math.min(field.from, time), Math.max(field.from, time)];
      const written = field.input.value.trim();
      field.input.value = (written ? written + '; ' : '') + clock(from, true) + '–' + clock(to, true);
      field.from = null;
      field.input.dispatchEvent(new Event('input', { bubbles: true }));
    }
    this.show(field);
  }

  button(input, what) {
    const button = el('button', { type: 'button', class: 'btn', title: 'The two times are written into the field' });
    const field = { input, button, what, from: null };
    this.fields.push(field);
    button.addEventListener('click', () => {
      button.blur();
      this.press(field);
    });
    input.addEventListener('input', () => this.draw());
    this.show(field);
    return button;
  }
}

function choice(part, pid, options, answers, answered) {
  const inputs = options.map((option) => {
    const input = el('input', { type: 'radio', name: pid, value: option });
    input.checked = answers.get(pid) === option;
    input.addEventListener('change', () => {
      answers.choose(pid, option);
      input.blur();
      answered();
    });
    return el('label', null, [input, el('span', { text: option })]);
  });
  return el('div', { class: 'row' }, [
    part.label ? el('span', { class: 'label', text: part.label }) : null,
    el('div', { class: 'seg', role: 'radiogroup', 'aria-label': part.label ?? null }, inputs)
  ]);
}

function field(part, pid, answers, marks, what) {
  const hint = part.label + (part.placeholder ? ': ' + part.placeholder : '');
  const input = el('input', { type: 'text', placeholder: hint, 'aria-label': part.label, autocomplete: 'off', spellcheck: 'false' });
  input.value = answers.get(pid) ?? '';
  input.addEventListener('input', () => answers.write(pid, input.value));
  return el('div', { class: 'row' }, [what ? marks.button(input, what) : null, input]);
}

function questionView(question, meta, answers, marks, player, answered) {
  const jumps = (question.at ?? []).map((time) => {
    const button = el('button', { type: 'button', class: 'btn' }, ['Go to ' + clock(time) + ', just before it comes in']);
    button.addEventListener('click', () => {
      button.blur();
      player.seek(time);
    });
    return el('div', { class: 'row' }, [button]);
  });
  const parts = question.parts.map((part, index) => {
    const pid = question.id + '.' + index;
    if (part.kind === 'radio') return choice(part, pid, meta.options[part.options], answers, answered);
    return field(part, pid, answers, marks, question.marks);
  });
  return el('div', { class: 'question' }, [el('p', { text: question.text }), jumps, parts]);
}

function soundView(item, around, params) {
  const player = new Sound(item.id, params);
  const audio = [el('div', { hidden: true }, item.tracks.map((track) => player.addTrack(track)))];
  const song = item.type === 'set';
  const buttons = [player.button(song ? 'The whole song' : 'The passage', 'all'), song ? item.tracks.map((track) => player.button(track.name, track.key)) : null];
  const back = el('button', { type: 'button', class: 'btn small' }, ['From the start']);
  back.addEventListener('click', () => {
    back.blur();
    player.seek(0);
  });
  const rows = [el('div', { class: 'buttons' }, [buttons, back]), el('div', { class: 'timed' }, [player.line, player.timeLabel])];
  const players = [player];
  if (around) {
    const long = around.tracks[0].duration;
    const passage = item.tracks[0].duration;
    const wide = new Sound(around.id, params, el('div', { class: 'asked', style: `left:${item.before / long * 100}%;width:${passage / long * 100}%` }));
    audio.push(el('div', { hidden: true }, [wide.addTrack(around.tracks[0])]));
    rows.push(el('div', { class: 'inside' }, [wide.button('In its piece, with 20 seconds before and after', 'all', true), wide.line]));
    wide.choose('all');
    players.push(wide);
  }
  player.choose('all');
  return { player, players, view: el('div', { class: 'sound' }, rows), audio };
}

function itemView(item, around, round, answers, answered) {
  const sound = soundView(item, around, round.spectrogram);
  const marks = new Marks(sound.player);
  const left = el('span', { class: 'left' });
  const source = [item.title + ' by ' + item.artist + ', ' + item.license + ', ', el('a', { href: item.url, target: '_blank', rel: 'noreferrer', text: 'its page' })];
  if (item.credit) source.push('. ' + item.credit.text + ', ', el('a', { href: item.credit.url, target: '_blank', rel: 'noreferrer', text: 'its page' }));
  const next = el('button', { type: 'button', class: 'btn next' }, ['Next →']);
  const view = el('section', { 'data-item': item.id, hidden: true }, [
    el('p', { class: 'why', text: item.why }),
    item.hear.map((text) => el('p', { text })),
    sound.view,
    item.questions.map((question) => questionView(question, round.meta, answers, marks, sound.player, answered)),
    el('div', null, [next, left]),
    el('p', { class: 'source' }, source),
    sound.audio
  ]);
  const asked = item.questions.flatMap((question) => question.optional ? [] : question.parts.flatMap((part, index) => part.kind === 'radio' ? [question.id + '.' + index] : []));
  return { id: item.id, view, next, left, asked, marks, player: sound.player, players: sound.players };
}

async function main() {
  const answers = new AnswerStore(document.getElementById('saved'));
  const [round] = await Promise.all([loadRound(), answers.load()]);
  if (!answers.count()) answers.show('', '');
  document.getElementById('loudness').append(loudnessControl());
  const steps = document.getElementById('steps');
  const list = document.getElementById('items');
  const byId = new Map(round.items.map((item) => [item.id, item]));
  let current = null;
  let views = [];
  const mark = () => {
    for (const one of views) {
      const open = one.asked.filter((pid) => answers.text(pid) === '').length;
      one.step.classList.toggle('answered', open === 0);
      one.step.classList.toggle('partial', open > 0 && open < one.asked.length);
      one.left.textContent = open === 0 ? 'All answered' : open === one.asked.length ? '' : open + ' left to answer here';
      one.left.classList.toggle('done', open === 0);
    }
  };
  const go = (one) => {
    if (current) {
      for (const player of current.players) player.close();
      current.view.hidden = true;
      current.step.classList.remove('current');
    }
    current = one;
    one.view.hidden = false;
    one.step.classList.add('current');
    for (const player of one.players) player.open();
    one.marks.draw();
    window.scrollTo(0, 0);
  };
  views = round.items.filter((item) => item.why).map((item, index) => {
    const one = itemView(item, byId.get(item.around), round, answers, mark);
    one.step = el('button', { type: 'button', class: 'btn' }, [String(index + 1)]);
    one.step.addEventListener('click', () => {
      one.step.blur();
      go(one);
    });
    steps.append(one.step);
    list.append(one.view);
    return one;
  });
  views.forEach((one, index) => {
    if (index + 1 === views.length) one.next.remove();
    else one.next.addEventListener('click', () => go(views[index + 1]));
  });
  mark();
  go(views[0]);
  document.addEventListener('keydown', (event) => {
    if (event.target.type === 'text' || event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.code === 'Space') {
      event.preventDefault();
      const playing = current.players.find((player) => player.playing) ?? current.player;
      playing.press(playing.heard);
    } else if (event.code === 'ArrowLeft' || event.code === 'ArrowRight') {
      event.preventDefault();
      const playing = current.players.find((player) => player.playing) ?? current.player;
      playing.seek(playing.time() + (event.code === 'ArrowLeft' ? -STEP_SECONDS : STEP_SECONDS));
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
    go: (id) => go(views.find((one) => one.id === id)),
    current: () => current.id,
    players: Object.fromEntries(views.flatMap((one) => one.players.map((player) => [player.id, player]))),
    answers: () => answers.values
  };
}

main();
