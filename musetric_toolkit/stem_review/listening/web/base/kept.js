const YEAR_SECONDS = 31536000;

export function kept(name) {
  const found = new RegExp('(?:^|; )' + name + '=(\\d+)').exec(document.cookie);
  return found && Number(found[1]);
}

export function keep(name, value) {
  document.cookie = name + '=' + value + '; max-age=' + YEAR_SECONDS + '; path=/; samesite=strict';
}
