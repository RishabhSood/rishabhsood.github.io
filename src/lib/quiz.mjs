const text = value => typeof value === 'string' && value.trim().length > 0;
const choice = value => text(value) || Number.isFinite(value);

export function validateQuiz(quiz) {
  const { type, question, answer, options, tolerance, explanation } = quiz;
  if (!text(question)) throw new Error('A quiz needs a question.');
  if (explanation !== undefined && !text(explanation)) throw new Error('Explanation must be text.');
  if (type === 'numeric') {
    if (!Number.isFinite(answer)) throw new Error('The numeric answer must be a finite number.');
    if (tolerance !== undefined && (!Number.isFinite(tolerance) || tolerance < 0)) {
      throw new Error('Tolerance must be a non-negative number.');
    }
  } else if (type === 'keyword') {
    if (!text(answer)) throw new Error('A keyword answer must be text.');
  } else if (type === 'single' || type === 'multi') {
    if (!Array.isArray(options) || options.length < 2 || !options.every(choice) || new Set(options.map(String)).size !== options.length) {
      throw new Error('Supply at least two distinct options.');
    }
    const answers = type === 'multi' ? answer : [answer];
    if (!Array.isArray(answers) || !answers.length || new Set(answers.map(String)).size !== answers.length ||
        !answers.every(value => choice(value) && options.map(String).includes(String(value)))) {
      throw new Error(type === 'multi' ? 'Use a list of distinct correct options as the answer.' : 'The answer must be one of the options.');
    }
  } else throw new Error('Quiz type must be single, multi, numeric or keyword.');
  if (type !== 'numeric' && tolerance !== undefined) throw new Error('Only numeric answers can have a tolerance.');
}

export function isCorrect({ type, answer, tolerance = 0 }, response) {
  if (type === 'multi') {
    const selected = new Set(response.map(String));
    return selected.size === answer.length && answer.every(value => selected.has(String(value)));
  }
  if (type === 'single') return String(answer) === response;
  const input = response.trim();
  if (type === 'keyword') return input.toLowerCase() === answer.trim().toLowerCase();
  const value = Number(input);
  if (!input || !Number.isFinite(value)) return false;
  if (!tolerance) return value === answer;
  const rounding = Number.EPSILON * Math.max(Math.abs(value), Math.abs(answer));
  return Math.abs(value - answer) <= tolerance + rounding;
}
