{
const D = window.MENDER, $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e };
const signed = (n, d = 3) => (n < 0 ? '−' : '+') + Math.abs(n).toFixed(d);
const still = matchMedia('(prefers-reduced-motion: reduce)');
let G = null; // GSAP, once it has loaded. Everything below works without it.
const moving = () => G && !still.matches;
const narrow = matchMedia('(max-width: 900px)');

const RULE = { R1: 'Missing disclosure', R2: 'Regulatory claim', R3: 'Absolute safety', R4: 'Testimonial', R5: 'False urgency', R6: 'Cure claim' };
const SECTION = { role: 'Role', rule_definitions: 'Rule definitions', decision_rules: 'Decision rules' };
const RUN = { nov: 'Full run, 8 November 2026', dec: 'Pilot, 24 and 25 December 2026' };
const CHECKS = ['Within limits', 'Better on unseen ads', 'No new broken replies', 'No rule gets worse', 'No solved ad breaks', 'Holds on a rerun'];
const STOP = { precheck_failed: 0, no_f1_gain: 1, parse_failures: 2, rule_recall_drop: 3, case_regression: 4, unstable_on_rerun: 5 };
const title = p => `Round ${p.round}, patch ${p.cand}`;

function why(p) {
  if (!p.reason) return 'It was never scored. The daily request quota ran out first.';
  if (p.reason === 'precheck_failed') return /copies/.test(p.detail) ? 'It copied six words in a row from an ad in the dataset.' : 'It made the prompt too long. Growth is capped at 25%.';
  if (p.reason === 'no_f1_gain') {
    if (p.f1 < 0) return p.tp > 0 ? 'It found more violations but raised so many false alarms that F1 fell.' : 'It raised false alarms without finding more violations, so F1 fell.';
    return p.f1 === 0 ? 'Its totals on the gate ads did not move.' : p.f1 < D.gate.f1 ? 'It helped a little, but by less than the gate asks for.' : 'F1 rose enough, but it found too few more violations.';
  }
  return { parse_failures: 'It scored better on the gate ads, but the reviewer gave more replies that could not be read.', rule_recall_drop: 'It scored better on the gate ads, but one rule was caught less often than before.', case_regression: 'It scored better on the gate ads, but broke an ad that the old prompt got right.', unstable_on_rerun: 'Its gain disappeared when it was run again.' }[p.reason];
}

/* The reviewer's reading of one training ad */
{
  let at = D.reviews.findIndex(r => r.extra.length === 0 && r.hit.length && r.missed.length);
  const show = () => {
    const r = D.reviews[at], n = r.text.length, kind = Array(n).fill('');
    const paint = (q, k) => { if (!q) return; const i = r.text.indexOf(q); if (i >= 0) for (let c = i; c < i + q.length; c++) kind[c] = k };
    r.labels.filter(l => r.missed.includes(l.rule)).forEach(l => l.quotes.forEach(q => paint(q, 'missed')));
    for (const good of [false, true]) r.preds.filter(p => r.hit.includes(p.rule) === good).forEach(p => paint(p.quote, good ? 'hit' : 'extra')); // caught wins where two quotes overlap
    const box = $('ad'); box.textContent = '';
    for (let i = 0; i < n;) { let j = i; while (j < n && kind[j] === kind[i]) j++; const t = r.text.slice(i, j); box.append(kind[i] ? el('mark', kind[i], t) : t); i = j }
    $('where').textContent = `Ad ${at + 1} of ${D.reviews.length}`;
    const bad = r.missed.length + r.extra.length;
    $('score').textContent = !bad ? (r.hit.length ? 'Fully right' : 'Fully right: this ad is clean') : [r.hit.length && `${r.hit.length} caught`, r.missed.length && `${r.missed.length} missed`, r.extra.length && `${r.extra.length} false alarm${r.extra.length > 1 ? 's' : ''}`].filter(Boolean).join(', ');
    const ul = $('found'); ul.textContent = '';
    const add = (rule, word, cls) => { const li = el('li'), h = el('b'); h.append(el('mark', cls, word), ' ' + RULE[rule]); li.append(h); const q = r.preds.find(p => p.rule === rule)?.quote; if (q && cls !== 'missed') li.append(el('q', '', q)); ul.append(li); return li };
    r.hit.forEach(x => add(x, 'Caught', 'hit'));
    r.missed.forEach(x => add(x, 'Missed', 'missed').append(el('span', '', x === 'R1' ? 'The marked words call for a notice that the ad leaves out.' : 'The marked words break this rule.')));
    r.extra.forEach(x => add(x, 'False alarm', 'extra').append(el('span', '', r.missed.includes(x) ? 'The rule is right but the quote is not the part that breaks it.' : 'This ad does not break the rule.')));
    if (!ul.children.length) ul.append(el('li', '', 'Nothing to find, and the reviewer flagged nothing.'));
  };
  const go = d => { at = (at + d + D.reviews.length) % D.reviews.length; show() };
  $('prev').onclick = () => go(-1); $('next').onclick = () => go(1); show();
}

/* Stitches */
const stitches = (box, list) => list.forEach(s => box.append(el('i', 'st ' + s)));
Object.entries(D.recall).forEach(([rule, [hit, all]]) => {
  const d = el('div', hit / all < .5 ? 'worst' : ''), row = el('div', 'row');
  row.setAttribute('aria-hidden', 'true'); stitches(row, Array.from({ length: all }, (_, i) => i < hit ? '' : 'no'));
  d.append(el('span', '', RULE[rule]), el('em', '', `${hit} of ${all} found`), row); $('rules').append(d);
});
document.querySelectorAll('#twice .row').forEach((row, n) => {
  row.setAttribute('role', 'img'); row.setAttribute('aria-label', `${D.twice[n].filter(Boolean).length} of ${D.twice[n].length} ads fully right`);
  stitches(row, D.twice[n].map((ok, i) => (ok ? '' : 'no') + (D.twice[0][i] !== D.twice[1][i] ? ' flip' : '')));
});

/* Patch book */
{
  const list = $('list'), open = $('open'), SPAN = .15; let run = '', chosen = null;
  const place = () => { const was = chosen.getBoundingClientRect().top; if (narrow.matches) chosen.after(open); else if (open.parentNode === list) list.after(open); const moved = chosen.getBoundingClientRect().top - was; if (moved) scrollBy({ top: moved, behavior: 'instant' }) };
  const pick = (p, btn) => {
    chosen?.setAttribute('aria-expanded', 'false'); chosen = btn; btn.setAttribute('aria-expanded', 'true');
    open.textContent = '';
    const top = el('div', 'top'), img = el('img'), txt = el('div'); img.src = `img/${p.id}.webp`; img.alt = ''; img.width = img.height = 520;
    txt.append(el('h3', '', p.reason ? 'Refused' : 'Not scored'), el('p', '', why(p)));
    if (p.f1 != null) txt.append(el('p', '', `F1 ${signed(p.f1)}, violations found ${p.tp < 0 ? '−' : '+'}${Math.abs(p.tp)}`));
    top.append(img, txt);
    const ol = el('ol', 'checks'), s = p.reason ? STOP[p.reason] : 1;
    CHECKS.forEach((c, i) => { const li = el('li', i < s ? '' : i === s && p.reason ? 'stop' : 'off', c); li.append(el('span', 'hide', i < s ? ', passed' : i === s && p.reason ? ', failed here' : ', not reached')); ol.append(li) });
    const dl = el('dl');
    [['It replaced', D.sections[p.section], 'old'], ['With', p.text, 'new'], ["The repair model's reason", p.why, '']].forEach(([t, v, c]) => { const d = el('div'); d.append(el('dt', '', t), el('dd', c, v)); dl.append(d) });
    open.append(top, ol, dl); place();
    if (moving()) G.fromTo(img, { rotation: -9, scale: .9 }, { rotation: 0, scale: 1, duration: .5, ease: 'back.out(2)' });
    window.ScrollTrigger?.refresh();
  };
  D.patches.forEach(p => {
    if (p.run !== run) list.append(el('h3', '', RUN[run = p.run]));
    const b = el('button'), img = el('img'), name = el('span'); b.type = 'button'; b.setAttribute('aria-expanded', 'false'); b.setAttribute('aria-controls', 'open');
    img.src = `img/${p.id}.webp`; img.alt = ''; img.width = img.height = 60; img.loading = 'lazy';
    name.append(el('b', '', title(p)), el('small', '', SECTION[p.section])); b.append(img, name);
    if (p.f1 == null) b.append(el('span', 'none', p.reason ? 'Stopped before scoring' : 'Never scored'));
    else {
      const bar = el('span', 'bar'), i = el('i', p.f1 < 0 ? 'dn' : ''), u = el('u', '', signed(p.f1)), w = Math.abs(p.f1) / SPAN * 50;
      i.style.width = w + '%'; if (p.f1 < 0) { i.style.right = '50%'; u.style.left = 'calc(60% + 8px)' } else { i.style.left = '50%'; u.style.right = 'calc(50% + 8px)' }
      bar.append(i, u); b.append(bar);
    }
    b.append(el('span', 'hide', why(p))); b.onclick = () => pick(p, b); list.append(b); if (p.id === 'nov-1-1') pick(p, b);
  });
  narrow.addEventListener('change', place);
}

/* Gate check G1, the same arithmetic as gate.gate_check */
const f1 = (tp, fp, fn) => tp + fp + fn ? 2 * tp / (2 * tp + fp + fn) : 1;
const G1 = (tp, fp) => { const B = D.base, now = f1(tp, fp, B.tp + B.fn - tp), was = f1(B.tp, B.fp, B.fn); return { now, gain: now - was, found: tp - B.tp, f1ok: now - was >= D.gate.f1 - 1e-9, tpok: tp - B.tp >= D.gate.tp } };
window.menderG1 = G1;
{
  const tp = $('tp'), fp = $('fp'), box = $('presets');
  const draw = () => {
    const r = G1(+tp.value, +fp.value); $('tpv').textContent = tp.value; $('fpv').textContent = fp.value;
    $('f1').textContent = r.now.toFixed(3); $('df1').textContent = `${signed(r.gain)} against the prompt`;
    const v = $('verdict'), pass = r.f1ok && r.tpok, head = pass ? 'Passes this check' : 'Refused', body = pass ? 'It would still have to keep replies readable, make no rule worse, break no ad the old prompt got right, and pass again on a rerun.' : !r.f1ok ? `F1 has to rise by at least ${D.gate.f1.toFixed(3)}.${r.tpok ? '' : ` It also needs ${D.gate.tp} more violations found.`}` : `F1 rises enough, but the patch needs at least ${D.gate.tp} more violations found. Fewer false alarms are not enough.`;
    if (v.textContent !== head + body) v.replaceChildren(el('b', '', head), body); // stay quiet while the answer is the same
    [...box.children].forEach(b => b.setAttribute('aria-pressed', b.dataset.tp === tp.value && b.dataset.fp === fp.value));
  };
  ['nov-1-1', 'nov-1-3', 'nov-2-3', 'nov-3-3'].forEach(id => {
    const p = D.patches.find(q => q.id === id), t = D.base.tp + p.tp, F = f1(D.base.tp, D.base.fp, D.base.fn) + p.f1;
    const alarms = Math.round(2 * t / F - 2 * t - (D.base.tp + D.base.fn - t)), b = el('button'), img = el('img'); // solve F1 for the false alarms
    b.type = 'button'; b.dataset.tp = t; b.dataset.fp = alarms; img.src = `img/${id}.webp`; img.alt = ''; img.width = img.height = 36;
    b.append(img, title(p)); b.onclick = () => { tp.value = t; fp.value = alarms; draw() }; box.append(b);
  });
  tp.oninput = fp.oninput = draw; draw();
}

/* Criteria: wording here, outcomes from the run */
{
  const TEXT = { S1: 'A patch is accepted', S1a: 'It improves the training ads', S1b: 'It clears the gate\'s scoring check', S1c: 'It breaks no rule and no ad', S2: 'A refused patch has a logged reason', S3: 'Test F1 rises by 0.050 or more, with more ads improved than worsened', S4: 'Test accuracy rises by 0.050 or more', S5: 'No rule is caught less often on test', S6: 'Broken replies do not rise and stay at 5% or less', S7: 'The gate refuses 3 deliberately bad patches', S8: 'A replay from the cache gives the same score', S9: 'A person finds at least 14 of 15 sampled ads labelled correctly', S10: 'The dataset has the planned shape and resists a keyword shortcut', S11: 'The full run finishes on the free tier', S12: 'Clean and adversarial ads do no worse' };
  [['FAIL', 'Not met', 'bad'], ['PASS', 'Met', '']].forEach(([s, name, cls]) => {
    const d = el('div'), ul = el('ul'); d.append(el('h3', cls, name), ul);
    D.criteria.filter(c => c[1] === s).forEach(([id]) => { const li = el('li'); li.append(el('b', '', id), el('span', '', TEXT[id])); ul.append(li) }); $('crit').append(d);
  });
}

$('copy').onclick = async () => {
  const t = $('copy').lastElementChild;
  try { await navigator.clipboard.writeText($('cmd').textContent); t.textContent = 'Copied' }
  catch { getSelection().selectAllChildren($('cmd')); t.textContent = 'Selected' }
  setTimeout(() => t.textContent = 'Copy', 1800);
};
document.querySelector('.menu').addEventListener('keydown', e => { if (e.key === 'Escape') { e.currentTarget.open = false; e.currentTarget.firstElementChild.focus() } });
document.querySelectorAll('.menu a').forEach(a => a.addEventListener('click', () => a.closest('details').open = false));

/* Hero: where the hole is on screen, and offering it a patch */
const hero = $('top'), patch = $('patch'), tag = $('tag'), pic = hero.querySelector('img');
const pos = { x: 0, y: 0, a: 0 }; // one object for good, because tweens hold on to it
let H = { x: 0, y: 0, r: 100 }, dock = { x: 0, y: 0 }, busy = false, turn = 0;
const put = () => { patch.style.transform = `translate(${pos.x}px,${pos.y}px) rotate(${pos.a}deg)` };
const queue = D.patches.filter(p => p.reason);
function measure() {
  const w = hero.clientWidth, h = hero.clientHeight, tall = narrow.matches, [iw, ih, hx, hy, hr, px, py] = tall ? [1000, 1900, 500, 1420, 235, .5, 1] : [2000, 1250, 1420, 645, 250, .72, .5];
  const s = Math.max(w / iw, h / ih); H = { x: hx * s + (w - iw * s) * px, y: hy * s + (h - ih * s) * py, r: hr * s };
  const size = H.r * (tall ? 1.5 : 1.75); patch.style.width = size + 'px';
  dock = tall ? { x: w - size * .8, y: H.y - H.r * 1.35 } : { x: Math.min(w - size * 1.02, H.x + H.r * .75), y: Math.max(76, H.y - H.r * 1.75) };
  tag.style.left = Math.min(H.x, w - 168) + 'px'; tag.style.top = Math.min(H.y + H.r * (tall ? .92 : 1.12), h - tag.offsetHeight - 14) + 'px';
  if (!busy) { Object.assign(pos, dock, { a: 8 }); put() }
}
const say = p => { tag.textContent = ''; tag.append(el('b', '', `Refused: ${title(p).toLowerCase()}`), el('span', '', why(p))) };
const load = () => { patch.src = `img/${queue[turn % queue.length].id}.webp` };
function offer() {
  if (busy) return; busy = true; G?.killTweensOf(pos); $('offer').setAttribute('aria-disabled', 'true');
  const p = queue[turn++ % queue.length], half = patch.offsetWidth / 2;
  const done = () => { load(); Object.assign(pos, dock, { a: 8 }); put(); busy = false; $('offer').removeAttribute('aria-disabled'); $('offer').textContent = 'Offer the next one' };
  if (!moving()) { say(p); done(); return }
  G.timeline({ onUpdate: put })
    .to(pos, { x: H.x - half, y: H.y - half, a: -3, duration: .55, ease: 'power3.inOut' })
    .to(pos, { a: 2, duration: .09, repeat: 5, yoyo: true, ease: 'none' }, '+=.25')
    .call(say, [p])
    .to(pos, { x: H.x - half + 90, y: hero.clientHeight + 60, a: 64, duration: .8, ease: 'power2.in' }, '+=.15')
    .call(() => { load(); pos.x = hero.clientWidth + 40; pos.y = dock.y - 60; pos.a = 40 })
    .to(pos, { x: () => dock.x, y: () => dock.y, a: 8, duration: .7, ease: 'back.out(1.3)' })
    .call(done);
}
$('offer').onclick = offer;
{
  let grab = null;
  patch.addEventListener('pointerdown', e => { if (busy || e.button) return; G?.killTweensOf(pos); grab = { x: e.clientX - pos.x, y: e.clientY - pos.y }; patch.setPointerCapture(e.pointerId); e.preventDefault() });
  patch.addEventListener('pointermove', e => { if (!grab) return; pos.x = e.clientX - grab.x; pos.y = e.clientY - grab.y; pos.a = 3; put() });
  const drop = () => {
    if (!grab) return; grab = null; const half = patch.offsetWidth / 2;
    if (Math.hypot(pos.x + half - H.x, pos.y + half - H.y) < H.r * 1.1) offer();
    else if (moving()) G.to(pos, { ...dock, a: 8, duration: .5, ease: 'back.out(1.4)', onUpdate: put }); else { Object.assign(pos, dock, { a: 8 }); put() }
  };
  ['pointerup', 'pointercancel', 'lostpointercapture'].forEach(t => patch.addEventListener(t, drop)); addEventListener('blur', drop);
}
measure(); const heroSize = new ResizeObserver(measure); heroSize.observe(hero); heroSize.observe(tag); document.fonts?.ready.then(measure);

/* Raking light over the cloth. One quad, drawn only when the light moves; the still image is the fallback. */
function light() {
  const cv = $('light'), gl = cv.getContext('webgl', { alpha: false, antialias: false }); if (!gl) return;
  const off = new AbortController(), on = (t, e, f) => t.addEventListener(e, f, { signal: off.signal, passive: true });
  const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s }, pr = gl.createProgram();
  gl.attachShader(pr, sh(gl.VERTEX_SHADER, 'attribute vec2 p;varying vec2 v;void main(){v=p*.5+.5;gl_Position=vec4(p,0.,1.);}'));
  gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, `precision mediump float;varying vec2 v;uniform sampler2D c,n;uniform vec2 size,k,o,l;uniform float a;
    void main(){vec2 q=vec2(v.x,1.-v.y);vec2 t=q*k+o;vec3 N=normalize(texture2D(n,t).xyz*2.-1.);vec2 d=(l-q)*vec2(size.x/size.y,1.);
    vec3 far=vec3(-.55,-.55,.63),near=normalize(vec3(d,.42));float g=max(0.,dot(N,far)),m=min(.92,max(0.,dot(N,near))*(.45+.95*exp(-dot(d,d)*2.6)));
    gl_FragColor=vec4(texture2D(c,t).rgb*(.36+mix(g,m,a)),1.);}`));
  gl.linkProgram(pr); if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) return; gl.useProgram(pr);
  const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW); gl.enableVertexAttribArray(0); gl.bindAttribLocation(pr, 0, 'p'); gl.vertexAttribPointer(gl.getAttribLocation(pr, 'p'), 2, gl.FLOAT, false, 0, 0);
  const U = n => gl.getUniformLocation(pr, n), u = { size: U('size'), k: U('k'), o: U('o'), l: U('l'), a: U('a') }, tex = [];
  gl.uniform1i(U('c'), 0); gl.uniform1i(U('n'), 1);
  let want = [.7, .4, 0], at = [.7, .4, 0], id = 0, seen = true;
  const draw = () => { id = 0; if (!seen || document.hidden) return; let gap = 0; for (let i = 0; i < 3; i++) { const d = want[i] - at[i]; at[i] += d * .12; gap += Math.abs(d) }
    gl.uniform2f(u.l, at[0], at[1]); gl.uniform1f(u.a, at[2]); gl.drawArrays(gl.TRIANGLES, 0, 3); if (gap > .002) id = requestAnimationFrame(draw) };
  const wake = () => { id = id || requestAnimationFrame(draw) };
  const size = () => { const w = hero.clientWidth, h = hero.clientHeight, dpr = Math.min(devicePixelRatio || 1, 1.5), s = Math.max(w / 2000, h / 1250); cv.width = w * dpr; cv.height = h * dpr; gl.viewport(0, 0, cv.width, cv.height);
    gl.uniform2f(u.size, w, h); gl.uniform2f(u.k, w / 2000 / s, h / 1250 / s); gl.uniform2f(u.o, .72 * (1 - w / 2000 / s), .5 * (1 - h / 1250 / s)); wake() };
  const pics = ['colour', 'normal'].map(k => { const i = new Image(); i.src = `img/cloth-wide-${k}.webp`; return i.decode().then(() => i) });
  const box = new ResizeObserver(size), view = new IntersectionObserver(e => { seen = e[0].isIntersecting; if (seen) wake() });
  const stop = () => { cancelAnimationFrame(id); off.abort(); box.disconnect(); view.disconnect(); cv.classList.remove('on'); tex.forEach(t => gl.deleteTexture(t)); gl.deleteBuffer(buf); gl.deleteProgram(pr) };
  Promise.all(pics).then(list => {
    if (off.signal.aborted) return;
    list.forEach((im, i) => { const t = gl.createTexture(); tex.push(t); gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, im); for (const [k, v] of [[gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_MIN_FILTER, gl.LINEAR]]) gl.texParameteri(gl.TEXTURE_2D, k, v) });
    size(); box.observe(hero); view.observe(hero); cv.classList.add('on');
    on(hero, 'pointermove', e => { if (e.pointerType === 'touch') return; const r = hero.getBoundingClientRect(); want = [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height, 1]; wake() });
    on(hero, 'pointerleave', () => { want[2] = 0; wake() }); on(window, 'blur', () => { want[2] = 0; wake() }); on(document, 'visibilitychange', wake);
    cv.addEventListener('webglcontextlost', stop, { once: true });
  }).catch(stop);
  return stop;
}

/* Motion: GSAP throughout, Lenis for scrolling. Both are skipped, not shortened, under reduced motion. */
document.querySelectorAll('[data-words]').forEach(h => {
  const t = h.textContent, show = el('span'); show.setAttribute('aria-hidden', 'true');
  t.split(' ').forEach((w, i) => show.append(i ? ' ' : '', el('span', 'w', w))); h.textContent = ''; h.append(el('span', 'hide', t), show);
});
function animate(intro) {
  G.registerPlugin(ScrollTrigger); const mm = G.matchMedia();
  mm.add('(prefers-reduced-motion: no-preference)', () => {
    const lenis = window.Lenis ? new Lenis({ anchors: true }) : null, tick = t => lenis.raf(t * 1000);
    if (lenis) { lenis.on('scroll', ScrollTrigger.update); G.ticker.add(tick); G.ticker.lagSmoothing(0) }
    if (intro) G.timeline({ defaults: { ease: 'power3.out' } })
      .from('h1 .w', { yPercent: 38, rotation: 5, duration: .8, stagger: .07 })
      .from('.pitch p, .acts', { y: 18, duration: .6, stagger: .08 }, .25)
      .from(pos, { x: () => hero.clientWidth + 40, a: 50, duration: .9, ease: 'back.out(1.2)', onUpdate: put }, .3);
    G.utils.toArray('main [data-words], footer [data-words]').forEach(h => G.from(h.querySelectorAll('.w'), { yPercent: 45, rotation: 4, duration: .6, stagger: .035, ease: 'back.out(1.6)', scrollTrigger: { trigger: h, start: 'top 88%' } }));
    G.from('#thread', { clipPath: 'inset(0 100% 0 0)', ease: 'none', scrollTrigger: { trigger: '.seam', start: 'top 85%', end: 'top 35%', scrub: .4 } });
    G.from('.steps li', { y: 28, stagger: .3, ease: 'none', scrollTrigger: { trigger: '.seam', start: 'top 85%', end: 'top 35%', scrub: .4 } });
    G.utils.toArray('.rules .row, .twice .row').forEach(r => G.from(r.children, { scaleX: .25, duration: .4, stagger: .025, ease: 'back.out(2)', scrollTrigger: { trigger: r, start: 'top 90%' } }));
    const fresh = () => ScrollTrigger.refresh(); document.fonts?.ready.then(fresh); addEventListener('load', fresh);
    return () => { removeEventListener('load', fresh); if (lenis) { G.ticker.remove(tick); lenis.destroy() } };
  });
}
{
  // The page is complete before these arrive. If they are slow, the intro is skipped so nothing jumps.
  const add = src => new Promise((ok, no) => { const s = el('script'); s.src = src; s.onload = ok; s.onerror = no; document.head.append(s) });
  const CDN = 'https://cdnjs.cloudflare.com/ajax/libs/gsap/3.12.5/', began = performance.now();
  add(CDN + 'gsap.min.js').then(() => Promise.all([add(CDN + 'ScrollTrigger.min.js'), add('https://cdn.jsdelivr.net/npm/lenis@1.1.20/dist/lenis.min.js').catch(() => {})]))
    .then(() => { G = window.gsap; animate(performance.now() - began < 1500) }).catch(() => {});
  let off = null; const wide = matchMedia('(prefers-reduced-motion: no-preference) and (min-width: 901px)');
  const lamp = () => { if (wide.matches) off = off || light(); else { off?.(); off = null } }; wide.addEventListener('change', lamp); lamp();
}
}
