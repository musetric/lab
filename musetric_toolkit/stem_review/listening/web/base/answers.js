const ROUTE = 'api/answers';
const TYPING_DELAY_MS = 700;
const CHOICE_DELAY_MS = 150;
const RETRY_MS = 4000;

function clock(iso) {
  return new Date(iso).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

export class AnswerStore {
  constructor(status) {
    this.status = status;
    this.values = {};
    this.revision = null;
    this.file = '';
    this.edits = 0;
    this.savedEdits = 0;
    this.timer = 0;
    this.inflight = false;
    this.failed = false;
    this.conflict = false;
  }

  async load() {
    const response = await fetch(ROUTE, { cache: 'no-store' });
    if (!response.ok) throw new Error('GET ' + ROUTE + ' answered HTTP ' + response.status);
    const body = await response.json();
    this.revision = body.revision;
    this.readOnly = body.read_only;
    this.session = body.session;
    this.values = body.answers;
    this.file = body.file;
    this.status.title = 'Every answer is saved to ' + body.file;
    const count = Object.keys(this.values).length;
    this.show(count ? 'saved ' + clock(body.saved) : 'answers are saved as you give them', '');
  }

  get(pid) {
    return this.values[pid];
  }

  text(pid) {
    const value = this.values[pid];
    return typeof value === 'string' ? value.trim() : '';
  }

  count() {
    return Object.keys(this.values).length;
  }

  choose(pid, value) {
    this.put(pid, value);
    this.schedule(CHOICE_DELAY_MS);
  }

  write(pid, value) {
    this.put(pid, value);
    this.schedule(TYPING_DELAY_MS);
  }

  put(pid, value) {
    if (value === '') delete this.values[pid];
    else this.values[pid] = value;
    this.edits++;
  }

  dirty() {
    return this.edits !== this.savedEdits;
  }

  unsaved() {
    return this.dirty() && (this.failed || this.conflict);
  }

  show(message, kind) {
    this.status.textContent = message;
    this.status.className = 'saved' + (kind ? ' ' + kind : '');
  }

  schedule(delay) {
    if (this.conflict) return;
    clearTimeout(this.timer);
    if (!this.failed) this.show('saving…', '');
    this.timer = setTimeout(() => this.save(), delay);
  }

  body(revision) {
    return JSON.stringify({ revision, answers: this.values, session: this.session });
  }

  async save() {
    if (this.inflight || this.conflict || !this.dirty()) return;
    this.inflight = true;
    const edits = this.edits;
    let response;
    try {
      response = await fetch(ROUTE, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: this.body(this.revision) });
    } catch (error) {
      this.fail('the server does not answer');
      return;
    } finally {
      this.inflight = false;
    }
    if (response.status === 409) {
      this.conflict = true;
      this.show('NOT SAVED: the answers file was changed by another tab; reload the page', 'err');
      return;
    }
    if (!response.ok) {
      this.fail('HTTP ' + response.status);
      return;
    }
    const state = await response.json();
    this.revision = state.revision;
    this.savedEdits = edits;
    this.failed = false;
    if (this.dirty()) {
      this.schedule(0);
      return;
    }
    this.show(state.saved ? 'saved ' + clock(state.saved) : 'saved', 'ok');
  }

  fail(reason) {
    this.failed = true;
    this.show('NOT SAVED: ' + reason + '; retrying every ' + RETRY_MS / 1000 + ' s', 'err');
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.save(), RETRY_MS);
  }

  flush() {
    if (!this.dirty() || this.conflict) return;
    clearTimeout(this.timer);
    const revision = this.inflight ? this.revision + 1 : this.revision;
    fetch(ROUTE, { method: 'PUT', keepalive: true, headers: { 'Content-Type': 'application/json' }, body: this.body(revision) }).catch(() => undefined);
  }
}
