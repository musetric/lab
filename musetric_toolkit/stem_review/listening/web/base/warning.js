export function warn(message) {
  const line = document.getElementById('warn');
  line.hidden = false;
  line.textContent = message;
  line.title = message;
}
