import { marksTab } from './by-eye.js';
import { el, plain, rich } from './dom.js';
import { growingField } from './growing.js';
import { layerColumns } from './layers.js';
import { Player } from './player.js';
import { byTab, Tabs } from './tabs.js';
import { ticksField } from './ticks.js';
import { togetherControl } from './together.js';

const FIRST_MORE_PART = 2;
const YOUR_WORDS = /, you wrote\./;
const MOST_ROOMY_TRACKS = 2;
const MOST_DENSE_TRACKS = 5;
const LABELS = {
  new: 'you have not labelled it yet',
  old: 'we already learn from it',
  check: 'we already learn from it and suspect a fault'
};

export function labelOf(item) {
  return item.label ? el('span', { class: 'tag ' + item.label, text: item.label, title: LABELS[item.label] }) : null;
}

function keyHints(isSet, tabs, together) {
  const key = (text) => el('kbd', { text });
  return [
    el('span', null, [key('Space'), ' play']),
    el('span', null, [key('←'), key('→'), ' 2 s']),
    el('span', null, [key('Shift'), '+wheel time']),
    el('span', null, [key('Ctrl'), '+wheel pitch']),
    isSet ? el('span', null, [key('1'), '–', key('9'), ' solo']) : null,
    isSet ? el('span', { class: 'k-extra' }, [key('Shift'), '+', key('1'), ' on/off']) : null,
    isSet ? el('span', { class: 'k-extra' }, [key('0'), ' clear solo']) : null,
    together ? el('span', null, [key('V'), ' voices together']) : null,
    tabs && tabs.tabs.length > 1 ? el('span', null, [key('Q'), key('E'), ' tab']) : null,
    el('span', null, [key('↑'), key('↓'), ' item'])
  ];
}

function detailsOf(item, lines, more) {
  return el('div', { class: 'details', hidden: true }, [
    lines.map((line) => el('p', null, rich(line))),
    el('p', { class: 'hmeta' }, [
      item.url ? el('a', { href: item.url, target: '_blank', rel: 'noopener noreferrer', text: item.url.replace(/^https:\/\//, '') }) : null,
      item.window ? el('span', { text: 'excerpt ' + item.window }) : null,
      item.source ? el('span', null, rich('source ' + item.source)) : null
    ]),
    more.map((line) => el('p', null, rich(line)))
  ]);
}

function head(item, player, progress, lines, more) {
  const details = detailsOf(item, lines, more);
  const button = el('button', { type: 'button', class: 'unfold', 'aria-expanded': 'false', text: lines.some((line) => YOUR_WORDS.test(line)) ? 'details, your notes' : 'details' });
  button.addEventListener('click', () => {
    button.blur();
    details.hidden = !details.hidden;
    button.setAttribute('aria-expanded', details.hidden ? 'false' : 'true');
  });
  const title = item.artist + ' — ' + item.title;
  const role = item.role === LABELS[item.label] ? '' : item.role;
  const gist = role || lines.find((line) => !YOUR_WORDS.test(line)) || '';
  return [
    el('div', { class: 'head' }, [
      el('div', { class: item.type === 'set' ? 'badge' : 'badge clip', text: item.id }),
      player.playButton,
      player.loop?.button,
      player.timeLabel,
      labelOf(item),
      el('div', { class: 'htitle', title: plain(title), text: plain(title) }),
      button,
      el('div', { class: 'hrole', title: plain(gist), text: plain(gist) }),
      player.hoverLabel,
      progress
    ]),
    details
  ];
}

function foot(tabs, isSet, layers, together) {
  return el('div', { class: 'foot' }, [tabs?.bar, layers?.element, together?.element, el('div', { class: 'keys' }, keyHints(isSet, tabs, together))]);
}

function answerField(name, label, control) {
  return el('label', { class: 'tfield ' + name }, [el('span', { class: 'tlabel' }, label), control]);
}

function choiceOf(track, asked, pid, questions) {
  const empty = track.now && pid.endsWith('.0') ? 'now: ' + track.now : undefined;
  return ticksField(pid, questions.options(asked.options), track.name + ': ' + asked.question, empty);
}

function moreField(item, track, n, qid, asked, index, questions) {
  const part = FIRST_MORE_PART + index;
  const pid = qid + '.' + part;
  const question = questions.add({
    qid, item: item.id, n: n + '.' + part, text: track.name + ': ' + asked.question, optional: !!asked.optional,
    parts: [{ pid, label: '', optional: false }]
  });
  question.number = el('span', { class: 'qn', text: question.n });
  const label = [question.number, ' ' + asked.question, question.optional ? el('span', { class: 'opt', text: ' · optional' }) : null];
  return answerField('tmore', label, choiceOf(track, asked, pid, questions));
}

function trackAnswers(item, track, n, kind, questions) {
  const qid = 'set' + item.id + '.' + track.key;
  const rolePid = qid + '.0';
  const notePid = qid + '.1';
  const question = questions.add({
    qid, item: item.id, n, text: track.name + ': ' + kind.question, optional: !!kind.optional,
    parts: [{ pid: rolePid, label: '', optional: false }, { pid: notePid, label: kind.note, optional: true }]
  });
  const note = growingField({
    'data-pid': notePid, placeholder: kind.note_placeholder || kind.note, title: kind.note,
    autocomplete: 'off', spellcheck: 'false', 'aria-label': track.name + ': ' + kind.note
  });
  question.number = el('div', { class: 'tnum', text: String(n) });
  const fields = el('div', { class: 'tanswers' }, [
    answerField('tmain', kind.question, choiceOf(track, kind, rolePid, questions)),
    answerField('tnote', kind.note, note),
    (kind.more ?? []).map((asked, order) => moreField(item, track, n, qid, asked, order, questions))
  ]);
  return { number: question.number, fields };
}

function trackRow(item, track, index, player, round, questions) {
  const kind = round.meta.part_kinds[track.kind];
  const n = index + 1;
  const answers = kind.question
    ? trackAnswers(item, track, n, kind, questions)
    : { number: el('div', { class: 'tnum', text: String(n) }), fields: el('div', { class: 'tanswers tabout', text: track.about || '' }) };
  track.onButton = el('button', { type: 'button', class: 'tg', 'aria-pressed': 'true' }, ['on']);
  track.soloButton = el('button', { type: 'button', class: 'tg solo', 'aria-pressed': 'false' }, ['solo']);
  track.onButton.addEventListener('click', () => player.flip(track, 'on'));
  track.soloButton.addEventListener('click', () => player.flip(track, 'solo'));
  const layers = track.layers?.element ?? (item.tracks.some((one) => one.layerFiles) ? layerColumns() : null);
  const about = track.about ? plain(track.about) : '';
  const name = el('div', { class: 'tname' });
  track.label = (number, text) => {
    answers.number.textContent = String(number);
    name.textContent = text;
    name.title = text + (about ? '\n' + about : '');
    track.onButton.title = 'Switch on or off (Shift+' + number + ')';
    track.soloButton.title = 'Solo (' + number + '); several solos add up';
  };
  track.label(n, track.name);
  track.row = el('div', { class: 'trow ' + track.kind, 'data-track': track.key }, [
    answers.number,
    el('div', { class: 'tpart' }, [
      name,
      el('div', { class: 'tlevel', title: track.sub || '', text: track.sub || '' })
    ]),
    el('div', { class: 'tbtns' }, [track.onButton, track.soloButton, layers]),
    answers.fields
  ]);
  return track.row;
}

export function questionTabs(item, first, player, questions) {
  let n = first;
  return byTab(item.questions).map(([name, asked]) => {
    const before = questions.list.length;
    const content = el('div', { class: 'qs' }, asked.map((question) => questions.row(item.id, question, n++, (time) => player.seek(time))));
    return { name, content, questions: questions.list.slice(before) };
  });
}

function renderSet(item, round, questions) {
  const player = new Player(item.id, round.spectrogram);
  const progress = el('div', { class: 'prog' });
  const tabbed = item.questions.some((question) => question.tab);
  const rows = el('div', { class: 'tracks' });
  rows.classList.toggle('dense', tabbed && item.tracks.length > MOST_ROOMY_TRACKS);
  rows.classList.toggle('packed', tabbed && item.tracks.length > MOST_DENSE_TRACKS);
  const before = questions.list.length;
  item.tracks.forEach((track, index) => {
    player.addTrack(track);
    const row = trackRow(item, track, index, player, round, questions);
    const asked = (one) => round.meta.part_kinds[one.kind].question;
    row.classList.toggle('same', index > 0 && asked(track) === asked(item.tracks[index - 1]));
    rows.appendChild(row);
  });
  const timeline = player.view(item.spectrogram, item.tracks[0].duration);
  player.applyMix();
  const together = togetherControl(item.tracks, player);
  const first = item.tracks.length + 1;
  const ofTracks = { name: 'Tracks', content: rows, questions: questions.list.slice(before) };
  const tabs = tabbed ? new Tabs([ofTracks, ...questionTabs(item, first, player, questions), ...marksTab(item.byEye, player, item.tracks[0].duration)]) : null;
  const answers = tabs ? tabs.panels
    : [rows, el('div', { class: 'qs' }, item.questions.map((question, index) => questions.row(item.id, question, first + index, (time) => player.seek(time))))];
  const more = [...item.notes, 'Gain: ' + item.gains, 'Licence: ' + item.license];
  const view = el('section', { class: tabs ? 'view fitted' : 'view', 'data-item': item.id, hidden: true }, [
    head(item, player, progress, item.cuts ?? [], more), timeline, foot(tabs, true, null, together), answers
  ]);
  player.draw(0);
  return { view, progress, player, tabs, together };
}

function renderClip(item, round, questions) {
  const player = new Player(item.id, round.spectrogram);
  const progress = el('div', { class: 'prog' });
  const track = item.tracks[0];
  player.addTrack(track);
  const timeline = player.view(item.spectrogram, track.duration);
  const tabs = item.questions.some((question) => question.tab) ? new Tabs([...questionTabs(item, 1, player, questions), ...marksTab(item.byEye, player, track.duration)]) : null;
  const rows = tabs ? tabs.panels
    : el('div', { class: 'qs' }, item.questions.map((question, index) => questions.row(item.id, question, index + 1, (time) => player.seek(time))));
  const view = el('section', { class: tabs || !item.questions.length ? 'view fitted' : 'view', 'data-item': item.id, hidden: true }, [
    head(item, player, progress, item.notes, ['Licence: ' + item.license]), timeline, foot(tabs, false, track.layers), rows
  ]);
  player.applyMix();
  player.draw(0);
  return { view, progress, player, tabs };
}

export function renderItem(item, round, questions) {
  if (item.type === 'set') return renderSet(item, round, questions);
  if (item.type === 'clip') return renderClip(item, round, questions);
  throw new Error('item ' + item.id + ' has an unknown type ' + item.type);
}
