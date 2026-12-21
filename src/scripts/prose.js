import mermaidURL from 'mermaid/dist/mermaid.min.js?url';
import { renderQuizzes } from './quizzes.js';

let loading;
let serial = 0;
function loadDiagrams() {
  loading ??= new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = mermaidURL;
    script.onload = () => {
      window.mermaid.initialize({
        startOnLoad: false, securityLevel: 'strict', suppressErrorRendering: true,
        theme: 'base', themeVariables: {
          primaryColor: '#f0eadc', primaryTextColor: '#25231f', primaryBorderColor: '#625e54',
          secondaryColor: '#fffdf6', tertiaryColor: '#f8f5ec', lineColor: '#625e54'
        }
      });
      resolve(window.mermaid);
    };
    script.onerror = () => reject(new Error('Could not load Mermaid. Reload the page to retry.'));
    document.head.append(script);
  });
  return loading;
}

export async function renderDiagrams(prose) {
  const diagrams = prose.querySelectorAll('code.mermaid');
  if (!diagrams.length) return;
  const mermaid = await loadDiagrams();
  for (const diagram of diagrams) {
    if (!diagram.isConnected) return;
    try {
      const { svg } = await mermaid.render(`diagram-${++serial}`, diagram.textContent);
      diagram.innerHTML = svg;
    } catch (error) {
      const warning = prose.ownerDocument.createElement('p');
      warning.className = 'diagram-error';
      warning.textContent = `Diagram error: ${error.message}`;
      diagram.parentElement.before(warning);
    }
  }
}

export function enhanceProse(prose) {
  renderQuizzes(prose);
  const math = [...prose.querySelectorAll('.katex:not(.katex-display > .katex)')];
  function measure() {
    // KaTeX glyphs can overhang their box by a few pixels. Only scroll a
    // formula that genuinely exceeds the available line width.
    const wide = math.map(el => el.scrollWidth > el.clientWidth + 5);
    math.forEach((el, i) => el.classList.toggle('wide-math', wide[i]));
  }
  const observer = new ResizeObserver(measure);
  observer.observe(prose);
  prose.ownerDocument.fonts.ready.then(measure);
  for (const bar of prose.querySelectorAll('.code-bar')) {
    const button = prose.ownerDocument.createElement('button');
    button.type = 'button';
    button.textContent = 'Copy';
    button.onclick = async () => {
      try {
        await navigator.clipboard.writeText(bar.nextElementSibling.textContent);
        button.textContent = 'Copied';
      } catch (error) {
        button.textContent = 'Copy unavailable';
        console.error(error);
      }
      setTimeout(() => { button.textContent = 'Copy'; }, 1800);
    };
    bar.append(button);
  }
  return () => observer.disconnect();
}
