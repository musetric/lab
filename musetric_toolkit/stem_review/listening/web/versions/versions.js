import { AnswerStore } from './answers.js';
import { el } from './dom.js';
import { loudnessControl } from './loudness.js';
import { Player } from './player.js';
import { loadRound } from './round.js';

const BEFORE_SECONDS = 1;
const AFTER_SECONDS = 1.2;
const WATCH_MS = 30;
const WHY = 'We want to take the hiss out of this singer’s recording before a computer learns from it. The hiss may go, but the singer’s breath must stay.';
const SAME = 'A and B are the same singing. In one of them the hiss is already out.';
const NO_PICTURE = { load: () => Promise.resolve(false), release: () => undefined, paint: () => false };

class Versions extends Player {
  constructor(item, params) {
    super(item.id, params);
    this.spectrogram = NO_PICTURE;
    this.until = null;
    this.pressed = null;
    this.buttons = [];
    this.gone = el('div', { class: 'gone' });
    setInterval(() => {
      if (this.playing && this.until !== null && this.time() >= this.until) this.stop();
    }, WATCH_MS);
  }

  choose(key) {
    for (const track of this.tracks) track.solo = track.key === key;
    this.applyMix();
  }

  hear(button, key, from, until) {
    if (this.playing && this.pressed === button) {
      this.stop();
      return;
    }
    this.choose(key);
    this.pressed = button;
    this.until = until;
    this.start(from);
  }

  whole(button, key) {
    const goOn = this.playing && this.until === null && this.pressed !== button;
    if (goOn) {
      this.choose(key);
      this.pressed = button;
      this.render();
      return;
    }
    this.hear(button, key, 0, null);
  }

  jump(time) {
    if (!this.playing) return;
    this.until = null;
    this.start(this.reachable(time));
  }

  draw(time) {
    super.draw(time);
    if (this.gone) this.gone.style.width = Math.min(100, time / this.dur() * 100) + '%';
  }

  render() {
    super.render();
    for (const button of this.buttons ?? []) button.setAttribute('aria-pressed', this.playing && button === this.pressed ? 'true' : 'false');
  }

  button(label, press, attributes) {
    const button = el('button', { type: 'button', class: 'btn', 'aria-pressed': 'false', ...attributes }, [label]);
    button.addEventListener('click', () => press(button));
    this.buttons.push(button);
    return button;
  }
}

function questionBox(item, answers, answered) {
  const question = item.questions[0];
  const [choice, comment] = question.parts.map((part, index) => question.id + '.' + index);
  const options = item.options.map((option) => {
    const input = el('input', { type: 'radio', name: choice, value: option });
    input.checked = answers.get(choice) === option;
    input.addEventListener('change', () => {
      answers.choose(choice, option);
      answered();
    });
    return el('label', null, [input, el('span', { text: option })]);
  });
  const field = el('input', { type: 'text', placeholder: 'a comment, if you like', 'aria-label': 'comment', autocomplete: 'off', spellcheck: 'false' });
  field.value = answers.get(comment) ?? '';
  field.addEventListener('input', () => answers.write(comment, field.value));
  return [el('p', { class: 'question', text: question.text }), el('div', { class: 'seg', role: 'radiogroup' }, options), field];
}

function songView(item, params, answers, answered) {
  const player = new Versions(item, params);
  const audio = el('div', { hidden: true }, item.tracks.map((track) => player.addTrack(track)));
  const whole = (label, key) => player.button('▶ ' + label, (button) => player.whole(button, key));
  const line = el('div', { class: 'line' }, [player.gone, item.moments.map((time) => el('div', { class: 'dot', style: 'left:' + time / player.dur() * 100 + '%' }))]);
  line.addEventListener('click', (event) => {
    const box = line.getBoundingClientRect();
    player.jump((event.clientX - box.left) / box.width * player.dur());
  });
  const moments = item.moments.flatMap((time, index) => {
    const once = (key) => player.button('▶ ' + key.toUpperCase(), (button) => player.hear(button, key, Math.max(0, time - BEFORE_SECONDS), time + AFTER_SECONDS), { 'aria-label': 'moment ' + (index + 1) + ' in ' + key.toUpperCase() });
    return [el('span', { text: 'Moment ' + (index + 1) }), once('a'), once('b'), el('span')];
  });
  const view = el('section', { 'data-item': item.id, hidden: true }, [
    el('p', { text: WHY }),
    el('p', { text: SAME }),
    el('div', { class: 'big' }, [whole('A', 'a'), whole('B', 'b'), whole('The song here', 'song')]),
    line,
    el('p', { class: 'where', text: 'You hear ' + item.role + ', from ' + item.window + ' of a song that lasts ' + item.song_length + '.' }),
    el('p', { text: 'Compare these moments:' }),
    el('div', { class: 'moments' }, moments),
    questionBox(item, answers, answered),
    el('p', { class: 'source' }, [item.title + ' by ' + item.artist + ', ' + item.license + ', ', el('a', { href: item.url, target: '_blank', rel: 'noreferrer', text: 'its page' })]),
    audio
  ]);
  player.choose('a');
  return { view, player };
}

async function main() {
  const answers = new AnswerStore(document.getElementById('saved'));
  const [round] = await Promise.all([loadRound(), answers.load()]);
  if (!answers.count()) answers.show('', '');
  document.getElementById('loudness').append(loudnessControl());
  const steps = document.getElementById('steps');
  const songs = document.getElementById('songs');
  const views = [];
  let current = -1;
  const mark = () => views.forEach((one) => one.step.classList.toggle('answered', answers.text(one.pid) !== ''));
  const go = (index) => {
    if (current >= 0) {
      views[current].player.close();
      views[current].view.hidden = true;
      views[current].step.classList.remove('current');
    }
    current = index;
    views[index].view.hidden = false;
    views[index].step.classList.add('current');
    views[index].player.open();
    window.scrollTo(0, 0);
  };
  round.items.forEach((item, index) => {
    const pid = item.questions[0].id + '.0';
    const built = songView({ ...item, options: round.meta.options[item.questions[0].parts[0].options] }, round.spectrogram, answers, mark);
    const step = el('button', { type: 'button', class: 'btn' }, [String(index + 1)]);
    step.addEventListener('click', () => go(index));
    steps.append(step);
    songs.append(built.view);
    if (index + 1 < round.items.length) {
      const next = el('button', { type: 'button', class: 'btn next' }, ['Next song →']);
      next.addEventListener('click', () => go(index + 1));
      built.view.querySelector('.source').before(next);
    }
    views.push({ ...built, step, pid });
  });
  mark();
  go(0);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') answers.save();
  });
  window.addEventListener('pagehide', () => answers.flush());
  window.listening = { go: (id) => go(round.items.findIndex((item) => item.id === id)), players: Object.fromEntries(round.items.map((item, index) => [item.id, views[index].player])), answers: () => answers.values };
}

main();
