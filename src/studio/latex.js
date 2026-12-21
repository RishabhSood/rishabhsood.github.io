import katex from 'katex';
import { mathOptions } from '../lib/math.mjs';

const tex = String.raw;
const groups = {
  Essentials: [
    [tex`\frac{a}{b}`, 'Fraction: numerator over denominator.'],
    [tex`\sqrt{x}`, 'Square root.'],
    [tex`\sqrt[n]{x}`, 'Nth root, with an optional index.'],
    [tex`x_{i}^{2}`, 'Subscript and superscript (index and power).'],
    [tex`\sum_{i=1}^{n} x_i`, 'Sum with lower and upper limits.'],
    [tex`\prod_{i=1}^{n} x_i`, 'Product over an index.'],
    [tex`\infty`, 'Infinity.'],
    [tex`\cdot`, 'Centered dot for multiplication or a dot product.'],
    [tex`\times`, 'Multiplication or vector cross product.'],
    [tex`\pm`, 'Plus or minus.'],
    [tex`\div`, 'Division sign.'],
    [tex`\binom{n}{k}`, 'Binomial coefficient, n choose k.'],
    [tex`\tfrac{a}{b}`, 'Compact text-size fraction.'],
    [tex`\dfrac{a}{b}`, 'Full display-size fraction.'],
    [tex`\boxed{x = 1}`, 'Draw a box around a result.']
  ],
  Calculus: [
    [tex`\lim_{x \to 0} f(x)`, 'Limit as x approaches zero.'],
    [tex`\frac{d}{dx} f(x)`, 'Ordinary derivative with respect to x.'],
    [tex`\frac{\partial f}{\partial x}`, 'Partial derivative with respect to x.'],
    [tex`\partial`, 'Partial differential symbol.'],
    [tex`\nabla f`, 'Gradient (del operator).'],
    [tex`\int_a^b f(x)\,dx`, 'Definite integral with limits and a thin space.'],
    [tex`\iint_D f\,dA`, 'Double integral over a region.'],
    [tex`\oint_C f\,dz`, 'Contour integral over a closed curve.'],
    [tex`\dot{x}`, 'First time derivative.'],
    [tex`\ddot{x}`, 'Second time derivative.'],
    [tex`\sum\limits_{i=1}^n i`, 'Force limits above and below an inline operator.']
  ],
  'Linear algebra': [
    ...['bmatrix', 'pmatrix', 'matrix', 'vmatrix', 'Bmatrix', 'Vmatrix'].map((name, i) => [
      tex`\begin{${name}}a & b \\ c & d\end{${name}}`,
      `Matrix with ${['square brackets', 'parentheses', 'no delimiters', 'determinant bars', 'braces', 'double bars'][i]}. Use & for columns and \\\\ for rows.`
    ]),
    [tex`\vec{v}`, 'Vector with an arrow accent.'],
    [tex`A^{\mathsf{T}}`, 'Matrix transpose.'],
    [tex`A^{-1}`, 'Matrix inverse.'],
    [tex`\det(A)`, 'Determinant.'],
    [tex`\langle u,v \rangle`, 'Inner product in angle brackets.'],
    [tex`\lVert v \rVert_2`, 'Euclidean norm in double bars.'],
    [tex`\otimes`, 'Tensor or Kronecker product.'],
    [tex`\oplus`, 'Direct sum or exclusive or.'],
    [tex`\circ`, 'Composition of functions.'],
    [tex`\cdots`, 'Horizontal centered dots.'],
    [tex`\ldots`, 'Horizontal baseline dots.'],
    [tex`\vdots`, 'Vertical dots.'],
    [tex`\ddots`, 'Diagonal dots.']
  ],
  Probability: [
    [tex`\mathbb{E}[X]`, 'Expectation or mean of a random variable.'],
    [tex`\Pr(A \mid B)`, 'Conditional probability of A given B.'],
    [tex`\operatorname{Var}(X)`, 'Variance using a named operator.'],
    [tex`X \sim \mathcal{N}(\mu,\sigma^2)`, 'Normal (Gaussian) distribution.'],
    [tex`\mathbb{1}_{A}`, 'Indicator function of an event.'],
    [tex`\underset{x}{\arg\max}\, f(x)`, 'Argmax: the input that maximizes a function.'],
    [tex`\underset{x}{\arg\min}\, f(x)`, 'Argmin: the input that minimizes a function.']
  ],
  'Sets and logic': [
    [tex`\mathbb{R}`, 'Real numbers in blackboard bold.'],
    [tex`\in`, 'Element of a set.'],
    [tex`\notin`, 'Not an element of a set.'],
    [tex`\emptyset`, 'Empty set.'],
    [tex`\subset`, 'Proper subset.'],
    [tex`\subseteq`, 'Subset or equal.'],
    [tex`\supseteq`, 'Superset or equal.'],
    [tex`\cup`, 'Union of sets.'],
    [tex`\cap`, 'Intersection of sets.'],
    [tex`\bigcup_{i=1}^n A_i`, 'Indexed union.'],
    [tex`\bigcap_{i=1}^n A_i`, 'Indexed intersection.'],
    [tex`\setminus`, 'Set difference.'],
    [tex`\forall`, 'For all (universal quantifier).'],
    [tex`\exists`, 'There exists (existential quantifier).'],
    [tex`\neg`, 'Logical negation (not).'],
    [tex`\land`, 'Logical and.'],
    [tex`\lor`, 'Logical or.'],
    [tex`\implies`, 'Implies, a double right arrow.'],
    [tex`\iff`, 'If and only if, logical equivalence.']
  ],
  'Relations and arrows': [
    [tex`\leq`, 'Less than or equal to.'],
    [tex`\geq`, 'Greater than or equal to.'],
    [tex`\neq`, 'Not equal to.'],
    [tex`\ll`, 'Much less than.'],
    [tex`\gg`, 'Much greater than.'],
    [tex`\approx`, 'Approximately equal.'],
    [tex`\equiv`, 'Equivalent or congruent.'],
    [tex`\propto`, 'Proportional to.'],
    [tex`\sim`, 'Similar to or distributed as.'],
    [tex`\perp`, 'Perpendicular or orthogonal.'],
    [tex`\rightarrow`, 'Right arrow.'],
    [tex`\leftarrow`, 'Left arrow.'],
    [tex`\leftrightarrow`, 'Two-way arrow.'],
    [tex`\longrightarrow`, 'Long right arrow.'],
    [tex`\mapsto`, 'Maps an input to an output.'],
    [tex`\xrightarrow{f}`, 'Right arrow with a label above it.'],
    [tex`\Rightarrow`, 'Double right arrow.'],
    [tex`\Leftarrow`, 'Double left arrow.']
  ],
  'Layout and text': [
    [tex`\begin{aligned}a &= b \\ &= c\end{aligned}`, 'Align multiple equations at &. Separate lines with \\\\.'],
    [tex`\begin{cases}x & x \geq 0 \\ -x & x < 0\end{cases}`, 'Piecewise function with a left brace.'],
    [tex`\left(\frac{a}{b}\right)`, 'Automatically size paired parentheses or delimiters.'],
    [tex`\Big[ x \Big]`, 'Manually sized square brackets.'],
    [tex`\lvert x \rvert`, 'Absolute value in vertical bars.'],
    [tex`\lceil x \rceil`, 'Ceiling: round up.'],
    [tex`\lfloor x \rfloor`, 'Floor: round down.'],
    [tex`\underbrace{a+b}_{s}`, 'Brace and label below an expression.'],
    [tex`\overbrace{a+b}^{s}`, 'Brace and label above an expression.'],
    [tex`\overset{!}{=}`, 'Place a symbol above another.'],
    [tex`\underset{i}{\min}`, 'Place a symbol below another.'],
    [tex`\text{if } x > 0`, 'Upright text with spaces inside math.'],
    [tex`\textbf{Result}`, 'Bold text.'],
    [tex`\texttt{CUDA}`, 'Monospace text.'],
    [tex`\textcolor{red}{x}`, 'Color an expression.'],
    [tex`\mathbf{x}`, 'Bold Latin letters and digits.'],
    [tex`\boldsymbol{\theta}`, 'Bold math symbols, including Greek letters.'],
    [tex`\mathcal{L}`, 'Calligraphic capital letters.'],
    [tex`\mathbfcal{L}`, 'Bold calligraphic letters (site macro).'],
    [tex`\mathrm{d}`, 'Upright Roman math letters.'],
    [tex`\hat{x}`, 'Hat accent, often an estimate.'],
    [tex`\bar{x}`, 'Bar accent, often the sample mean.'],
    [tex`\tilde{x}`, 'Tilde accent.'],
    [tex`\widetilde{ABC}`, 'Wide tilde over several characters.'],
    [tex`a \quad b`, 'One em of horizontal space.'],
    [tex`a \qquad b`, 'Two ems of horizontal space.']
  ],
  Functions: 'sin cos tan arcsin arccos arctan sinh cosh tanh exp log ln max min sup inf arg gcd'.split(' ')
    .map(name => [`\\${name} x`, `Typeset ${name} as a mathematical operator.`]),
  Greek: ('alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi pi varpi rho varrho sigma varsigma tau upsilon phi varphi chi psi omega ' +
    'Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega').split(' ')
    .map(name => [`\\${name}`, `${name.startsWith('var') ? 'Variant' : name[0] === name[0].toUpperCase() ? 'Uppercase' : 'Lowercase'} Greek ${name.replace(/^var/, '')}.`])
};

export function searchCommands(query, category = '') {
  const input = query.trim().replace(/^\\/, '');
  const words = input.toLowerCase().split(/\s+/);
  const matches = [];
  for (const [group, entries] of Object.entries(groups)) {
    if (category && category !== group) continue;
    for (const [code, description] of entries) {
      const search = `${code} ${description} ${group}`.toLowerCase();
      if (!words.every(word => search.includes(word))) continue;
      const command = code.match(/^\\([a-zA-Z]+)/)?.[1];
      const exact = command === input || group.toLowerCase() === input.toLowerCase();
      const rank = !input || exact ? 0 : command?.toLowerCase().startsWith(words[0]) ? 1 : 2;
      matches.push({ code, description, rank });
    }
  }
  return matches.sort((a, b) => a.rank - b.rank);
}

export function delimiters(source, from, code) {
  const prefix = source.slice(0, from);
  const line = prefix.slice(prefix.lastIndexOf('\n') + 1);
  const displays = prefix.match(/^[ \t]*\$\$[ \t]*$/gm);
  const dollars = line.replace(/\\.|`[^`]*`/g, '').match(/\$+/g);
  if (displays?.length % 2 || dollars?.length % 2) return ['', ''];
  return code.startsWith('\\begin{') ? ['\n\n$$\n', '\n$$\n\n'] : ['$', '$'];
}

export function setupReference(insert, reportError) {
  const query = document.querySelector('#latex-query');
  const category = document.querySelector('#latex-category');
  const results = document.querySelector('#latex-results');
  const template = document.querySelector('#latex-example');
  for (const group of Object.keys(groups)) category.add(new Option(group, group));

  function search() {
    const matches = searchCommands(query.value, category.value);
    document.querySelector('#latex-count').textContent = `${matches.length} ${matches.length === 1 ? 'result' : 'results'}`;
    results.replaceChildren();
    results.scrollTop = 0;
    if (!matches.length) results.textContent = 'Try a command name or change the category.';
    let index = 0;
    const more = document.createElement('button');
    more.className = 'button';
    more.textContent = 'Show more';
    function append() {
      more.remove();
      for (const { code, description } of matches.slice(index, index + 16)) {
        const item = template.content.firstElementChild.cloneNode(true);
        katex.render(code, item.querySelector('.formula'), mathOptions);
        item.querySelector('code').textContent = code;
        item.querySelector('p').textContent = description;
        item.querySelector('.link').onclick = () => insert(code);
        const copy = item.querySelector('.copy');
        copy.onclick = async () => {
          try {
            await navigator.clipboard.writeText(code);
            copy.textContent = 'Copied';
            setTimeout(() => { copy.textContent = 'Copy'; }, 1500);
          } catch (error) { reportError(error); }
        };
        results.append(item);
        index++;
      }
      if (index < matches.length) results.append(more);
    }
    more.onclick = append;
    append();
  }
  query.oninput = category.onchange = search;
  query.onkeydown = event => {
    if (event.key !== 'Enter' || event.isComposing) return;
    event.preventDefault();
    results.querySelector('.link')?.click();
  };
  search();
}
