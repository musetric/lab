function oneLine(text) {
  return text.replace(/\s*\n\s*/g, ' / ');
}

export function summaryText(round, items, questions, answers) {
  const lines = [round.meta.summary_title, 'Exported ' + new Date().toLocaleString('en-GB'), 'Answers file: ' + answers.file, ''];
  const empty = [];
  const partial = [];
  for (const item of items) {
    const stats = questions.stats(item.id);
    if (!stats.any) {
      empty.push(item.id);
      continue;
    }
    for (const question of questions.ofItem(item.id)) {
      const given = question.parts.map((part) => {
        const value = answers.text(part.pid);
        if (!value) return '';
        return part.label ? part.label + ': ' + oneLine(value) : oneLine(value);
      }).filter(Boolean);
      if (given.length) lines.push(item.id + ': ' + question.n + '. ' + question.text + ' — ' + given.join('; '));
    }
    lines.push('');
    if (stats.missing.length) partial.push(item.id + ' (no answer to ' + (stats.missing.length > 1 ? 'questions ' : 'question ') + stats.missing.join(', ') + ')');
  }
  if (empty.length) lines.push('No answers: ' + empty.join(', ') + '.');
  if (partial.length) lines.push('Partly answered: ' + partial.join('; ') + '.');
  if (!empty.length && !partial.length) lines.push('Every item is answered.');
  return lines.join('\n');
}
