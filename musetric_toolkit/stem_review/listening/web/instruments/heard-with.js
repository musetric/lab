const ON = 'on';
const OFF = 'off';
const NOT_PLAYED = 'not played';

const lift = () => document.querySelector('.lift input');
const now = () => (lift().checked ? ON : OFF);

export function keepHeardWith(item, { view, player }, answers) {
  const key = 'set' + item.id + '.lift-silence';
  const heard = new Set();
  const { sound } = player;
  player.sound = () => {
    sound.call(player);
    heard.add(now());
  };
  document.addEventListener('change', ({ target }) => {
    if (target === lift() && player.playing) heard.add(now());
  });
  view.addEventListener('input', () => {
    const given = [...view.querySelectorAll('[data-pid]')].some((node) => node.value !== '');
    const before = answers.text(key).split(', ');
    const all = [ON, OFF].filter((one) => heard.has(one) || before.includes(one));
    answers.put(key, given ? all.join(', ') || NOT_PLAYED : '');
  });
}
