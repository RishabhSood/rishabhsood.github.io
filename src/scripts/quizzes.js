import { isCorrect, validateQuiz } from '../lib/quiz.mjs';

const labels = { single: 'Choose one', multi: 'Select all that apply', numeric: 'Numeric answer', keyword: 'Keyword' };

export function renderQuizzes(prose) {
  const doc = prose.ownerDocument;
  prose.querySelectorAll('self-check').forEach((check, index) => {
    let quiz;
    try {
      quiz = JSON.parse(check.dataset.quiz);
      validateQuiz(quiz);
    } catch (error) {
      check.textContent = `Invalid quiz: ${error.message}`;
      return;
    }
    const label = doc.createElement('span');
    label.className = 'eyebrow';
    label.textContent = `Self-check · ${labels[quiz.type]}`;
    const group = doc.createElement('fieldset');
    const prompt = doc.createElement('legend');
    prompt.textContent = quiz.question;
    group.append(prompt);
    const options = ['single', 'multi'].includes(quiz.type);
    if (options) {
      for (const option of quiz.options) {
        const row = doc.createElement('label');
        const box = doc.createElement('input');
        box.type = quiz.type === 'multi' ? 'checkbox' : 'radio';
        box.name = `quiz-${index}`;
        box.value = String(option);
        row.append(box, String(option));
        group.append(row);
      }
    } else {
      const input = doc.createElement('input');
      input.setAttribute('aria-label', labels[quiz.type]);
      input.placeholder = 'Your answer';
      input.type = quiz.type === 'numeric' ? 'number' : 'text';
      if (quiz.type === 'numeric') input.step = 'any';
      input.onkeydown = event => { if (event.key === 'Enter') submit.click(); };
      group.append(input);
      if (quiz.tolerance) {
        const hint = doc.createElement('small');
        hint.textContent = `Accepted tolerance: ±${quiz.tolerance}`;
        group.append(hint);
      }
    }
    const output = doc.createElement('output');
    output.setAttribute('aria-live', 'polite');
    const submit = doc.createElement('button');
    submit.type = 'button';
    submit.className = 'button';
    submit.textContent = 'Check answer';
    group.oninput = () => { output.textContent = ''; };
    submit.onclick = () => {
      const selected = [...group.querySelectorAll('input:checked')].map(box => box.value);
      if (options ? !selected.length : !group.querySelector('input').value.trim()) {
        output.textContent = options ? 'Select an answer first.' : 'Enter an answer first.';
        return;
      }
      const response = options ? (quiz.type === 'multi' ? selected : selected[0]) : group.querySelector('input').value;
      const correct = isCorrect(quiz, response);
      output.textContent = [correct ? 'Correct.' : 'Not quite. Try again.', quiz.explanation].filter(Boolean).join(' ');
    };
    check.replaceChildren(label, group, submit, output);
  });
}
