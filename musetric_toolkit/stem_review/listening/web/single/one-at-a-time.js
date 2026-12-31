const POLL_MS = 20;

function hearOne(player) {
  const choose = (index) => {
    if (!player.tracks[index]) return;
    player.tracks.forEach((track, place) => { track.solo = place === index; });
    player.applyMix();
  };
  player.toggleSolo = choose;
  player.toggleOn = choose;
  player.clearSolo = () => choose(0);
  for (const track of player.tracks) {
    track.onButton.hidden = true;
    track.soloButton.textContent = 'hear this';
    track.soloButton.title = 'Hear this one; the others go silent and keep in step';
  }
  choose(0);
}

function start() {
  if (!window.listening) {
    setTimeout(start, POLL_MS);
    return;
  }
  Object.values(window.listening.players).forEach(hearOne);
  for (const extra of document.querySelectorAll('.k-extra')) extra.hidden = true;
  document.documentElement.dataset.oneAtATime = 'yes';
}

start();
