import { warn } from './warning.js';

const ROUTE = 'data/words.json';
const ATTRIBUTES = ['title', 'placeholder', 'aria-label'];
const SEPARATORS = ['\n', ' + ', ' · '];
const LATIN = /[a-z]/i;

let words = { language: 'en', exact: {}, patterns: [] };

function known(text) {
  if (Object.hasOwn(words.exact, text)) return words.exact[text];
  const found = words.patterns.find(([pattern]) => pattern.test(text));
  return found ? text.replace(...found) : null;
}

function said(text) {
  if (!LATIN.test(text)) return text;
  const bare = text.trim();
  const whole = known(bare);
  if (whole !== null) return text.replace(bare, () => whole);
  const separator = SEPARATORS.find((one) => bare.includes(one));
  return separator ? text.split(separator).map(said).join(separator) : text;
}

function translate(node) {
  if (node.nodeType === Node.TEXT_NODE) {
    const text = said(node.data);
    if (text !== node.data) node.data = text;
    return;
  }
  for (const name of ATTRIBUTES) {
    const before = node.getAttribute(name);
    const after = before && said(before);
    if (after !== before) node.setAttribute(name, after);
  }
}

function translateAll(root) {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT);
  if (root.nodeType === Node.ELEMENT_NODE || root.nodeType === Node.TEXT_NODE) translate(root);
  while (walker.nextNode()) translate(walker.currentNode);
}

export async function speak() {
  const response = await fetch(ROUTE, { cache: 'no-store' });
  if (!response.ok) {
    warn('The page has no words.json in its data folder, so it stays English.');
    return;
  }
  const { language, exact, patterns, look } = await response.json();
  words = { language, exact, patterns: patterns.map(([pattern, text]) => [new RegExp(pattern), text]) };
  document.documentElement.lang = language;
  if (look) document.documentElement.classList.add(look);
  translateAll(document);
  new MutationObserver((records) => {
    for (const record of records) {
      if (record.type === 'childList') record.addedNodes.forEach(translateAll);
      else translate(record.target);
    }
  }).observe(document, { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ATTRIBUTES });
}
