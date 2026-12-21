const hero = document.querySelector('.hero');
const canvas = hero.querySelector('canvas');
const ctx = canvas.getContext('2d');
const toggle = document.querySelector('#motion');
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
let playing = !reduced.matches;
let visible = true;
let elapsed = 0;
let last;
let frame;
const tau = Math.PI * 2;
const { sin, cos } = Math;
let columns;

function draw() {
  const t = elapsed / 1000;
  ctx.clearRect(-500, -500, 1000, 1000);
  const ink = getComputedStyle(canvas).color;
  ctx.fillStyle = ink;
  // Sample a twisted annular sheet. Each radial row has a different phase.
  for (let j = 0; j < columns; j++) {
    const a = tau * j / columns + t * .062;
    const u = a - t * .14;
    const x = cos(a);
    const y = sin(a);
    for (let i = 0; i < 33; i++) {
      const v = i / 32 * 2 - 1;
      const phase = 5 * u + v * 3.6 + .37 * sin(3 * a + t * .29);
      const radius = 344 + 46 * v + 59 * sin(phase) + 14 * cos(3 * u + 2 * v);
      const depth = (1 + cos(phase + .7)) / 2;
      const marker = i === 26 && j % (columns / 3) === 0;
      const r = marker ? 5.5 : .68 + depth * .95;
      ctx.globalAlpha = marker ? 1 : .11 + .64 * depth;
      if (marker) ctx.fillStyle = '#ef522f';
      ctx.beginPath();
      ctx.arc((x - .07 * v * y) * radius, (y + .07 * v * x) * radius, r, 0, tau);
      ctx.fill();
      if (marker) ctx.fillStyle = ink;
    }
    ctx.globalAlpha = 1;
  }
}

function loop(now) {
  if (now - last >= 1000 / 30) {
    elapsed += now - last;
    last = now;
    draw();
  }
  frame = requestAnimationFrame(loop);
}
function update() {
  cancelAnimationFrame(frame);
  const running = playing && visible && !document.hidden;
  hero.classList.toggle('paused', !running);
  toggle.classList.toggle('playing', playing);
  toggle.querySelector('span').textContent = playing ? 'Pause motion' : 'Play motion';
  if (running) {
    last = performance.now();
    frame = requestAnimationFrame(loop);
  }
}
function resize() {
  const size = Math.round(canvas.clientWidth * Math.min(devicePixelRatio, 2));
  canvas.width = canvas.height = size;
  columns = canvas.clientWidth < 600 ? 210 : 276;
  ctx.setTransform(size / 1000, 0, 0, size / 1000, size / 2, size / 2);
  draw();
}
resize();
new ResizeObserver(resize).observe(canvas);
new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; update(); }).observe(hero);
new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
document.addEventListener('visibilitychange', update);
reduced.onchange = () => { playing = !reduced.matches; update(); };
toggle.onclick = () => { playing = !playing; update(); };
update();
