const DATA_ROUTE = 'data/';

export function el(tag, attrs, kids) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs ?? {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === 'class') node.className = value;
    else if (key === 'text') node.textContent = value;
    else node.setAttribute(key, value === true ? '' : String(value));
  }
  for (const kid of [kids ?? []].flat(Infinity)) {
    if (kid === null || kid === undefined || kid === '' || kid === false) continue;
    node.appendChild(typeof kid === 'string' ? document.createTextNode(kid) : kid);
  }
  return node;
}

export function rich(text) {
  const fragment = document.createDocumentFragment();
  String(text).split('`').forEach((part, index) => {
    if (part) fragment.appendChild(index % 2 ? el('code', { text: part }) : document.createTextNode(part));
  });
  return fragment;
}

export function plain(text) {
  return String(text).replace(/`/g, '');
}

export function dataUrl(src) {
  return DATA_ROUTE + src.split('/').map(encodeURIComponent).join('/');
}
