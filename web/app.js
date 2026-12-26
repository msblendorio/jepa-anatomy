'use strict';
// interface language: the one chosen with the button, otherwise the browser's. tx(Italian, English) picks the text
const LANG = localStorage.getItem('lang') || (navigator.language.startsWith('it') ? 'it' : 'en');
const tx = (it, en) => LANG === 'it' ? it : en;
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const num = (x, d = 1) => x == null ? '–' : Number(x).toLocaleString(tx('it-IT', 'en-US'), { minimumFractionDigits: d, maximumFractionDigits: d });
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const LABEL = { 'agent x': tx('agente, orizzontale', 'agent, horizontal'), 'agent y': tx('agente, verticale', 'agent, vertical'), 'block x': tx('blocco, orizzontale', 'block, horizontal'), 'block y': tx('blocco, verticale', 'block, vertical'), 'distractor x': tx('disturbo, orizzontale', 'distractor, horizontal'), 'distractor y': tx('disturbo, verticale', 'distractor, vertical') };
const NAMES = { pusht: tx('Push-T: spingere un blocco', 'Push-T: push a block'), tworooms: tx('TwoRoom: passare da una porta', 'TwoRoom: go through a door'), fourroom: tx('FourRoom: quattro stanze, tre livelli', 'FourRoom: four rooms, three levels') };

const S = { tab: 'architecture', edit: 'start', step: 0, moves: [], layer: 11, head: 0, seed: 0, squeeze: 0, push: 50, way: 90, before: false, event: 'teleport', at: 2, what: 'agent', luck: 42, color: null, node: 'predictor',
  plan: { rounds: 30, samples: 300, horizon: 5, attempts: 2 } };
const DARK = matchMedia('(prefers-color-scheme:dark)');
let view = 0; // changes at every redraw: late answers of an earlier view are dropped

async function api(route, body, signal) {
  const r = await fetch('/api/' + route, body ? { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Lang': LANG }, body: JSON.stringify(body), signal } : {});
  if (body && r.ok && r.headers.get('Content-Type').includes('ndjson')) return r;
  const d = await r.json();
  if (!r.ok) throw Error(d.error);
  return d;
}
async function* lines(route, body, signal) { // one JSON per line, as they arrive
  const reader = (await api(route, body, signal)).body.pipeThrough(new TextDecoderStream()).getReader();
  for (let rest = ''; ;) {
    const { value, done } = await reader.read();
    if (done) return;
    const parts = (rest + value).split('\n');
    rest = parts.pop();
    for (const p of parts) { const e = JSON.parse(p); if (e.error) throw Error(e.error); yield e; }
  }
}
const warn = e => { const w = $('#warning'); if (e?.name === 'AbortError') return; w.hidden = !e; w.textContent = e ? (e instanceof TypeError ? tx('Il server non risponde: riavvia l\'app dal terminale.', 'The server is not responding: restart the app from the terminal.') : e.message) : ''; };
const request = extra => ({ world: S.world.name, state: S.start, moves: S.moves, goal: S.goal, layout: S.layout, ...extra });
const image = src => new Promise(ok => { const i = new Image(); i.onload = () => ok(i); i.src = src; });

// ---- the scene ----

const pusht = () => S.world.name === 'pusht', fourroom = () => S.world.name === 'fourroom';
const names = () => Object.entries(LABEL).filter(([k]) => k.startsWith('agent') || pusht() && k.startsWith('block') || fourroom() && k.startsWith('distractor')).map(e => e[1]);
const TEE = [[-60, 0], [60, 0], [60, 30], [15, 30], [15, 120], [-15, 120], [-15, 30], [-60, 30]];
const turned = (s, [x, y]) => [s[2] + x * Math.cos(s[4]) - y * Math.sin(s[4]), s[3] + x * Math.sin(s[4]) + y * Math.cos(s[4])];
function outline(c, k, s, color, dash = [5, 4]) { // agent and block as outlines, in world units
  c.save(); c.strokeStyle = color; c.lineWidth = 2.5; c.setLineDash(dash);
  c.beginPath(); c.arc(s[0] * k, s[1] * k, (pusht() ? 15 : fourroom() ? 7 : 10) * k, 0, 7); c.stroke();
  if (pusht()) { c.beginPath(); TEE.forEach((p, i) => { const [x, y] = turned(s, p); i ? c.lineTo(x * k, y * k) : c.moveTo(x * k, y * k); }); c.closePath(); c.stroke(); }
  c.restore();
}
function path(c, k, points, color, dash = [], width = 2.5, dots = true) {
  c.save(); c.strokeStyle = c.fillStyle = color; c.lineWidth = width; c.setLineDash(dash);
  c.beginPath(); points.forEach((p, i) => i ? c.lineTo(p[0] * k, p[1] * k) : c.moveTo(p[0] * k, p[1] * k)); c.stroke();
  if (dots) points.forEach(p => { c.beginPath(); c.arc(p[0] * k, p[1] * k, 3.5, 0, 7); c.fill(); });
  c.restore();
}
async function drawFrame(canvas, src, overlay) {
  const c = canvas.getContext('2d'), i = await image(src);
  c.imageSmoothingEnabled = true; c.drawImage(i, 0, 0, canvas.width, canvas.height);
  overlay?.(c, canvas.width / S.world.size);
}
const planning = () => ['energy', 'plan'].includes(S.tab);
const goalMode = () => S.edit === 'goal' && planning();
function drawScene(ghost) {
  const d = S.data, goal = goalMode();
  if (!d) return;
  drawFrame($('#scene'), goal ? S.goalFrame : d.frames[planning() ? 0 : S.step], (c, k) => {
    if (ghost) return outline(c, k, ghost, css('--accent'), []);
    if (goal) return outline(c, k, S.goal, css('--goal'), []);
    if (planning()) return outline(c, k, S.goal, css('--goal'), []);
    path(c, k, d.states, css('--real'));
    if (S.tab === 'hierarchy') return;
    if (S.tab === 'prediction') { path(c, k, d.read_dream, css('--dream'), [6, 4]); outline(c, k, d.read_dream[S.step], css('--dream')); }
  });
  const L = [];
  if (planning()) L.push(['--goal', tx('obiettivo', 'goal')]);
  else {
    if (S.moves.length) L.push(['--real', tx('percorso reale', 'real path')]);
    if (S.tab === 'prediction') L.push(['--dream', tx('immaginato', 'imagined'), 1]);
  }
  $('#scene-legend').innerHTML = legend(L);
}
const legend = L => L.map(([v, t, dash]) => `<span><i class="${dash ? 'dash' : ''}" style="--c:var(${v})"></i>${t}</span>`).join('');
function drawStage() {
  const d = S.data, goal = goalMode();
  $('#edit').hidden = !planning();
  $$('#edit button').forEach(b => b.setAttribute('aria-pressed', (b.dataset.e === 'goal') === goal));
  $('#controls').hidden = planning();
  $('#stage-title').textContent = goal ? tx('L\'obiettivo', 'The goal') : planning() || !S.step ? tx('La scena', 'The scene') : tx(`Dopo la mossa ${S.step}`, `After move ${S.step}`);
  const what = pusht() ? tx('la pallina blu o il blocco grigio', 'the blue ball or the gray block') : fourroom() ? tx('la pallina rossa o quella blu', 'the red ball or the blue one') : tx('la pallina rossa', 'the red ball');
  $('#hint').textContent = planning() ? tx(`Trascina ${what} per spostare ${goal ? 'l\'obiettivo' : 'la partenza'}.`, `Drag ${what} to move the ${goal ? 'goal' : 'start'}.`)
    : tx(`Clicca dove vuoi mandare la pallina: ogni clic è una mossa di 5 passi. Nella scena iniziale puoi trascinare ${what}.`, `Click where the ball should go: each click is a move of 5 steps. In the starting scene you can drag ${what}.`);
  if (S.layout) $('#hint').textContent += ' ' + tx('Stai usando lo spazio che hai costruito.', 'You are using the space you built.');
  $('#turn').hidden = !pusht() || !(planning() || S.step === 0);
  if (pusht()) $('#angle').value = Math.round((goal ? S.goal : S.start)[4] * 180 / Math.PI) % 360;
  $('#film').innerHTML = d.frames.map((f, i) => `<button data-i="${i}" aria-pressed="${i === S.step}"><img src="${f}" alt="">${i ? i : tx('inizio', 'start')}</button>`).join('');
  $('#undo').disabled = !S.moves.length;
  $$('#controls .sq').forEach(b => { b.disabled = S.moves.length >= S.max; });
  drawScene();
}
let ticket = 0;
async function refresh() { // the scene changed: compute everything again
  const t = ++ticket;
  try {
    const [d, g] = await Promise.all([api('analyze', request()), api('analyze', request({ state: S.goal, moves: [] }))]);
    if (t !== ticket) return;
    warn(); S.data = d; S.goalFrame = g.frames[0]; S.step = Math.min(S.step, S.moves.length);
    S.start = d.states[0]; S.goal = g.states[0]; // the server moves things out of the walls
    $('#r-enc').textContent = num(d.ms.encode) + ' ms'; if (S.moves.length) $('#r-pred').textContent = num(d.ms.predict) + ' ms';
    drawStage(); draw();
  } catch (e) { warn(e); }
}
function addMove(x, y) {
  if (S.moves.length >= S.max) return warn(Error(tx(`Al massimo ${S.max} mosse: togline una.`, `At most ${S.max} moves: remove one.`)));
  S.moves.push([x, y]); S.step = S.moves.length; refresh();
}
{
  const cv = $('#scene');
  let drag = null;
  const at = e => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) / r.width * S.world.size, (e.clientY - r.top) / r.height * S.world.size]; };
  cv.onpointerdown = e => {
    if (!S.data) return;
    const p = at(e), goal = goalMode(), s = goal ? S.goal : S.start;
    if (planning() || S.step === 0) {
      const near = (i, r) => Math.hypot(p[0] - s[i], p[1] - s[i + 1]) < r;
      const [bx, by] = pusht() ? turned(s, [0, 45]) : [];
      if (near(0, S.world.size / 18)) drag = { s, i: 0, off: [s[0] - p[0], s[1] - p[1]] };
      else if (fourroom() && near(2, 12)) drag = { s, i: 2, off: [s[2] - p[0], s[3] - p[1]] };
      else if (pusht() && Math.hypot(p[0] - bx, p[1] - by) < 62) drag = { s, i: 2, off: [s[2] - p[0], s[3] - p[1]] };
    }
    if (drag) cv.setPointerCapture(e.pointerId); else if (!planning()) addMove(...p);
  };
  cv.onpointermove = e => { if (!drag) return; const p = at(e); [0, 1].forEach(j => { drag.s[drag.i + j] = Math.min(S.world.size - 8, Math.max(8, p[j] + drag.off[j])); }); drawScene(drag.s); };
  cv.onpointerup = cv.onpointercancel = () => { if (drag) { drag = null; S.step = 0; refresh(); } };
}
$('#angle').onchange = e => { (goalMode() ? S.goal : S.start)[4] = e.target.value * Math.PI / 180; S.step = 0; refresh(); };
$('#film').onclick = e => { const b = e.target.closest('button'); if (b) { S.step = +b.dataset.i; drawStage(); if (['encoder', 'action', 'prediction', 'whatif'].includes(S.tab)) draw(); } };
$('#undo').onclick = () => { S.moves.pop(); refresh(); };
$('#reset').onclick = () => { example(); refresh(); };
$('#controls').addEventListener('click', e => {
  const d = e.target.closest('[data-d]')?.dataset.d.split(',').map(Number); if (!d) return;
  const p = S.data.states.at(-1), far = S.world.size / (pusht() ? 6 : 9);
  addMove(p[0] + d[0] * far, p[1] + d[1] * far);
});
$('#edit').onclick = e => { const b = e.target.closest('button'); if (b) { S.edit = b.dataset.e; drawStage(); } };
function example() {
  S.start = [...S.world.start]; S.goal = [...S.world.goal]; S.step = 0; S.edit = 'start';
  S.moves = fourroom() ? [[112, 56], [112, 56], [112, 56], [130, 56], [165, 60], [165, 60], [168, 90], [168, 90]] : pusht() ? [[190, 240], [260, 250], [330, 260], [330, 330]] : [[100, 60], [125, 49], [150, 60], [165, 100]];
}

// ---- pieces shared by the tabs ----

const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
const rgb = v => { const c = document.createElement('canvas').getContext('2d'); c.fillStyle = v; const h = c.fillStyle; return [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)); };
function strip(canvas, v, top = 2.5) { // positive teal, negative rust, near zero gray
  canvas.width = v.length; canvas.height = 1;
  const c = canvas.getContext('2d'), mid = rgb(css('--line')), pos = rgb(css('--real')), neg = rgb(css('--err'));
  v.forEach((x, i) => { c.fillStyle = `rgb(${mix(mid, x > 0 ? pos : neg, Math.min(1, Math.abs(x) / top))})`; c.fillRect(i, 0, 1, 1); });
}
const vec = (label, color, id) => `<div class="vec"><span style="--c:var(${color})">${label}</span><canvas class="str" id="${id}" role="img" aria-label="${label}"></canvas></div>`;
const stats = L => `<div class="stats">${L.map(([v, t]) => `<div><b>${v}</b><span>${t}</span></div>`).join('')}</div>`;
const table = (head, rows) => `<div class="scx"><table><tr>${head.map(h => `<th>${h}</th>`).join('')}</tr>${rows.map(r => `<tr>${r.map((x, i) => `<td class="${!i ? '' : /\d/.test(x) || x === '–' ? 'n' : 'w'}">${x}</td>`).join('')}</tr>`).join('')}</table></div>`;
let popAt = null;
function tip(e, html) { const p = $('#pop'); p.innerHTML = html; p.hidden = false; const x = e.clientX || popAt?.right || 0, y = e.clientY || popAt?.top || 0; p.style.left = Math.min(x + 14, innerWidth - p.offsetWidth - 8) + 'px'; p.style.top = Math.max(8, Math.min(y + 14, innerHeight - p.offsetHeight - 8)) + 'px'; }
const hideTip = () => { $('#pop').hidden = true; };

/** Line chart with one value per step. series: [name, color variable, values, dashed] */
function chart(el, xs, series, xLabel, yLabel) {
  const W = Math.min(820, Math.max(320, el.clientWidth)), H = 270, L = 52, R = 16, T = 28, B = 40, high = Math.max(1e-6, ...series.flatMap(s => s[2].filter(v => v != null)));
  const ten = 10 ** Math.floor(Math.log10(high / 4)), tick = [1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10].map(m => m * ten).find(t => t * 4 >= high), top = tick * 4;
  const X = i => L + (xs.length < 2 ? .5 : i / (xs.length - 1)) * (W - L - R), Y = v => T + (1 - v / top) * (H - T - B), w = (W - L - R) / Math.max(1, xs.length - 1);
  const every = Math.ceil(xs.length / 12), digits = tick >= 5 || tick % 1 === 0 ? 0 : tick >= .5 ? 1 : 3;
  el.innerHTML = `<div class="legend">${legend(series.map(s => [s[1], s[0], s[3]]))}</div>
    <svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(yLabel)}"><text x="${L}" y="17">${esc(yLabel)}</text>
    ${[0, .25, .5, .75, 1].map(f => `<line x1="${L}" x2="${W - R}" y1="${Y(top * f)}" y2="${Y(top * f)}"/><text x="${L - 7}" y="${Y(top * f) + 4}" text-anchor="end">${num(top * f, digits)}</text>`).join('')}
    ${xs.map((x, i) => i % every ? '' : `<text x="${X(i)}" y="${H - 22}" text-anchor="middle">${x}</text>`).join('')}<text x="${(L + W - R) / 2}" y="${H - 5}" text-anchor="middle">${esc(xLabel)}</text>
    ${series.map(([, c, v, dash]) => `<g style="--c:var(${c})"><polyline class="${dash ? 'dash' : ''}" points="${v.map((y, i) => y == null ? '' : X(i) + ',' + Y(y)).join(' ')}"/>${v.length > 12 ? '' : v.map((y, i) => y == null ? '' : `<circle cx="${X(i)}" cy="${Y(y)}" r="4.5"/>`).join('')}</g>`).join('')}
    ${xs.map((x, i) => `<g class="hit" data-i="${i}"><rect x="${X(i) - w / 2}" y="${T}" width="${w}" height="${H - T - B}"/><line x1="${X(i)}" x2="${X(i)}" y1="${T}" y2="${H - B}"/></g>`).join('')}</svg>
    <details><summary>${tx('Tabella dei valori', 'Table of values')}</summary>${table([xLabel, ...series.map(s => s[0])], xs.map((x, i) => [x, ...series.map(s => num(s[2][i], 2))]))}</details>`;
  const svg = $('svg', el);
  svg.onpointermove = e => { const i = e.target.closest('.hit')?.dataset.i; if (i == null) return hideTip(); tip(e, `<b>${esc(xLabel)} ${xs[i]}</b>` + series.map(s => `<div><span><i style="--c:var(${s[1]})"></i>${s[0]}</span><span class="mono">${num(s[2][i], 2)}</span></div>`).join('')); };
  svg.onpointerleave = hideTip;
}
/** Energy map: d.grid has d.n × d.n values, null = not measured. The scale goes under the canvas. */
function heat(cv, scale, d, note) {
  const vals = d.grid.filter(x => x != null), lo = Math.min(...vals), hi = Math.max(...vals), q = cv.width / d.n, c = cv.getContext('2d');
  const near = [94, 36, 20], far = [253, 236, 224], mid = [226, 120, 62], shade = t => t < .5 ? mix(near, mid, t * 2) : mix(mid, far, t * 2 - 1);
  c.fillStyle = '#8a979d'; c.fillRect(0, 0, cv.width, cv.width);
  d.grid.forEach((x, i) => { if (x == null) return; c.fillStyle = `rgb(${shade((x - lo) / (hi - lo || 1))})`; c.fillRect(i % d.n * q, Math.floor(i / d.n) * q, q + .5, q + .5); });
  scale.innerHTML = `<div style="max-width:520px;height:10px;border-radius:3px;margin:8px 0 2px;background:linear-gradient(90deg,rgb(${near}),rgb(${mid}),rgb(${far}))"></div><div style="max-width:520px;display:flex;justify-content:space-between"><span>${note[0]}${num(lo, 0)}</span><span>${note[1]}${num(hi, 0)}</span></div>${note[2]}`;
  cv.onpointermove = e => { const r = cv.getBoundingClientRect(), x = d.grid[Math.floor((e.clientY - r.top) / r.height * d.n) * d.n + Math.floor((e.clientX - r.left) / r.width * d.n)]; x == null ? hideTip() : tip(e, `${tx('energia', 'energy')} <b class="mono">${num(x, 0)}</b>`); };
  cv.onpointerleave = hideTip;
}
const needMoves = () => S.moves.length ? '' : `<div class="warning">${tx('Aggiungi almeno una mossa: clicca sulla scena a destra.', 'Add at least one move: click on the scene on the right.')}</div>`;

// ---- tabs ----

const TABS = {
  architecture: tx('Architettura', 'Architecture'), encoder: tx('Dall\'immagine ai numeri', 'From picture to numbers'), action: tx('L\'azione', 'The action'), prediction: tx('La predizione', 'The prediction'),
  latent: tx('Spazio latente', 'Latent space'), surprise: tx('Sorpresa', 'Surprise'), whatif: tx('E se…?', 'What if…?'), energy: tx('Energia', 'Energy'), plan: tx('Pianificazione', 'Planning'), hierarchy: tx('Gerarchia', 'Hierarchy'), build: tx('Costruisci', 'Build'),
};
const DRAW = {
  async architecture(v, ok) {
    const a = await api('architecture', request()); if (!ok()) return;
    const n = x => num(x, 0), d = S.data, k = Math.min(1, S.moves.length), M = x => num(x / 1e6, 1) + tx(' milioni di parametri', ' million parameters');
    const box = (id, tint, x, y, w, t, s) => `<g class="node" role="button" tabindex="0" data-n="${id}" aria-pressed="${S.node === id}" style="--tint:var(${tint})"><rect x="${x}" y="${y}" width="${w}" height="48" rx="6"/><text class="t" x="${x + w / 2}" y="${y + 21}">${t}</text><text class="s" x="${x + w / 2}" y="${y + 38}">${s}</text></g>`;
    const go = (p, dash) => `<path class="fl ${dash ? 'dash' : ''}" d="${p}" marker-end="url(#pu)"/>`;
    v.innerHTML = `<h2>${tx('Predire lo stato, non l\'immagine', 'Predict the state, not the picture')}</h2>
      <p>${tx('Un world model risponde alla domanda: "se faccio questo, che cosa succede?". Una JEPA risponde senza disegnare il futuro: trasforma ogni immagine in uno stato, cioè una lista di numeri, e predice lo stato successivo. Clicca su un blocco.', 'A world model answers the question: "if I do this, what happens?". A JEPA answers without drawing the future: it turns each picture into a state, a list of numbers, and predicts the next state. Click on a block.')}</p>
      <svg class="diagram" viewBox="0 0 800 470"><defs><marker id="pu" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L8 4L0 8z"/></marker></defs>
      <image href="${d.frames[0]}" x="60" y="332" width="110" height="110"/><text x="115" y="460">${tx('immagine adesso', 'picture now')}</text>
      <image href="${d.frames[k]}" x="630" y="332" width="110" height="110"/><text x="685" y="460">${tx('immagine dopo la mossa', 'picture after the move')}</text>
      <text x="400" y="400" class="t">${tx('una mossa', 'one move')}</text><text x="400" y="417" class="s">5 ${tx('passi', 'steps')}, 10 ${tx('numeri', 'numbers')}</text>
      ${go('M115 330V302')}${go('M685 330V302')}${go('M400 384V302')}
      ${box('encoder', '--img', 30, 252, 170, 'Encoder', tx('immagine → stato', 'picture → state'))}${box('encoder', '--img', 600, 252, 170, 'Encoder', tx('lo stesso, stessi pesi', 'the same one, same weights'))}
      ${box('action', '--act', 310, 252, 180, tx('Encoder delle azioni', 'Action encoder'), `10 → ${a.dim} ${tx('numeri', 'numbers')}`)}
      ${go('M115 250V218')}${go('M685 250V218')}${go('M400 250V162')}
      ${box('state', '--real', 45, 168, 140, tx('Stato z', 'State z'), `${a.dim} ${tx('numeri', 'numbers')}`)}${box('state', '--real', 615, 168, 140, tx('Stato vero z′', 'True state z′'), `${a.dim} ${tx('numeri', 'numbers')}`)}
      ${go('M115 166V134H308')}
      ${box('predictor', '--dream', 310, 110, 180, 'Predictor', tx(`guarda fino a ${a.history} stati`, `looks at up to ${a.history} states`))}
      ${go('M492 134H558')}${box('guess', '--dream', 560, 110, 80, 'ẑ′', tx('predetto', 'predicted'))}
      ${go('M600 108V64H648')}${go('M700 166V90')}
      ${box('loss', '--err', 650, 40, 100, tx('Errore', 'Error'), '|ẑ′ − z′|²')}
      ${box('sigreg', '--err', 45, 40, 180, 'SIGReg', tx('solo in addestramento', 'only in training'))}${go('M75 166V90', 1)}
      </svg><div class="say" id="panel" aria-live="polite"></div>
      <h3>${tx('Che cosa la distingue', 'What sets it apart')}</h3>
      ${table(['', tx('Modello generativo', 'Generative model'), 'JEPA'], [
        [tx('Che cosa predice', 'What it predicts'), tx('ogni pixel o parola', 'every pixel or word'), tx('uno stato astratto', 'an abstract state')],
        [tx('Dettagli imprevedibili', 'Unpredictable details'), tx('deve inventarli', 'must make them up'), tx('può ignorarli', 'can ignore them')],
        [tx('Rischio tipico', 'Typical risk'), tx('spreca capacità sui dettagli', 'wastes capacity on details'), tx('collasso: stati tutti uguali', 'collapse: all states equal')]])}
      ${a.levels > 1 ? `<div class="say">${tx('<b>Qui ce ne sono tre, uno sopra l\'altro.</b> Il disegno mostra il livello 1. Gli altri due hanno la stessa forma, ma partono dallo stato del livello sotto e guardano più lontano: vedi la scheda Gerarchia.', '<b>Here there are three, one on top of the other.</b> The drawing shows level 1. The other two have the same shape, but start from the state of the level below and look further ahead: see the Hierarchy tab.')}</div><p class="note">${tx(`Il modello è H-JEPA (Zhang, Terver, Rabbat, LeCun, Balestriero, 2026), con i pesi pubblicati dagli autori: ${n(a.params.total)} parametri.`, `The model is H-JEPA (Zhang, Terver, Rabbat, LeCun, Balestriero, 2026), with the weights published by the authors: ${n(a.params.total)} parameters.`)}</p>` : `<p class="note">${tx(`Il modello è LeWorldModel (Maes, Le Lidec, Scieur, LeCun, Balestriero, 2026), con i pesi pubblicati dagli autori: ${n(a.params.total)} parametri. Altre JEPA, come I-JEPA e V-JEPA, evitano il collasso in un altro modo: una seconda copia dell'encoder che cambia lentamente.`, `The model is LeWorldModel (Maes, Le Lidec, Scieur, LeCun, Balestriero, 2026), with the weights published by the authors: ${n(a.params.total)} parameters. Other JEPAs, such as I-JEPA and V-JEPA, avoid collapse in another way: a second copy of the encoder that changes slowly.`)}</p>`}`;
    const TEXT = {
      encoder: [`Encoder · ${M(a.params.encoder)}`, tx(`Un Vision Transformer: taglia l'immagine in 16×16 quadratini da ${a.patch} pixel e la elabora in ${a.enc_layers} layer con ${a.enc_heads} teste di attenzione. Tiene solo un token riassuntivo e lo riduce a ${a.dim} numeri. I due encoder del disegno sono lo stesso.`, `A Vision Transformer: it cuts the picture into 16×16 squares of ${a.patch} pixels and processes it in ${a.enc_layers} layers with ${a.enc_heads} attention heads. It keeps only a summary token and reduces it to ${a.dim} numbers. The two encoders in the drawing are the same one.`)],
      action: [`${tx('Encoder delle azioni', 'Action encoder')} · ${M(a.params.action)}`, tx('Una mossa dura 5 passi. L\'encoder li riunisce (orizzontale e verticale: 10 numeri) e li trasforma in un vettore che regola ogni layer del predictor.', 'A move lasts 5 steps. The encoder takes them together (horizontal and vertical: 10 numbers) and turns them into a vector that steers every layer of the predictor.')],
      state: [tx('Lo stato', 'The state'), tx(`${a.dim} numeri che riassumono l'intera immagine. Nessuno ha detto al modello che cosa metterci: posizione e angolo degli oggetti ci finiscono perché servono a predire.`, `${a.dim} numbers that sum up the whole picture. Nobody told the model what to put there: the position and angle of objects end up in it because they help to predict.`)],
      predictor: [`Predictor · ${M(a.params.predictor)}`, tx(`Il vero world model. Un transformer di ${a.pred_layers} layer e ${a.pred_heads} teste: riceve lo stato e l'azione e restituisce lo stato dopo la mossa. Per guardare più lontano riusa le proprie predizioni come ingresso.`, `The actual world model. A transformer with ${a.pred_layers} layers and ${a.pred_heads} heads: it takes the state and the action and returns the state after the move. To look further ahead it reuses its own predictions as input.`)],
      guess: [tx('Lo stato predetto', 'The predicted state'), tx('Quello che il modello si aspetta. Non è un\'immagine e il modello non sa disegnarla: in quest\'app lo leggiamo confrontandolo con scene conosciute.', 'What the model expects. It is not a picture and the model cannot draw it: in this app we read it by comparing it with known scenes.')],
      loss: [tx('Errore di predizione', 'Prediction error'), tx('La distanza tra lo stato predetto e quello vero. In addestramento si riduce; dopo serve a misurare la sorpresa e, contro un obiettivo, a scegliere le azioni.', 'The distance between the predicted and the true state. Training reduces it; afterwards it measures surprise and, against a goal, it helps choose actions.')],
      sigreg: ['SIGReg', tx('Con il solo errore di predizione esiste un trucco: dare a tutte le immagini lo stesso stato, così l\'errore è zero e il modello non serve a nulla. È il collasso. SIGReg lo impedisce chiedendo che gli stati siano distribuiti come una campana in ogni direzione. Vedi la scheda Spazio latente.', 'With the prediction error alone there is a cheat: give every picture the same state, so the error is zero and the model is useless. That is collapse. SIGReg prevents it by asking the states to follow a bell curve in every direction. See the Latent space tab.')],
    };
    const pick = id => { S.node = id; $$('.node', v).forEach(x => x.setAttribute('aria-pressed', x.dataset.n === id)); $('#panel').innerHTML = `<b>${TEXT[id][0]}</b><br>${TEXT[id][1]}`; };
    $$('.node', v).forEach(x => { x.onclick = () => pick(x.dataset.n); x.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(x.dataset.n); } }; });
    pick(S.node);
  },

  async encoder(v, ok) {
    const s = S.data.states[S.step], d = await api('encoder', request({ state: s })); if (!ok()) return;
    const read = S.data.read_z[S.step], rows = names();
    const map = (l, h) => h ? d.attention[l][h - 1] : d.attention[l][0].map((_, i) => d.attention[l].reduce((t, x) => t + x[i], 0) / d.attention[l].length);
    v.innerHTML = `<h2>${tx('Un\'immagine diventa 192 numeri', 'A picture becomes 192 numbers')}</h2>
      <p>${tx('L\'encoder divide l\'immagine in 256 quadratini. Un token riassuntivo li osserva, layer dopo layer: più un quadratino è acceso, più conta. Scegli un layer.', 'The encoder splits the picture into 256 squares. A summary token looks at them, layer after layer: the brighter a square, the more it counts. Pick a layer.')}</p>
      <div class="two"><div><canvas class="sq-c" id="big" width="448" height="448" role="img" aria-label="${tx('Mappa di attenzione', 'Attention map')}"></canvas></div>
      <div><div class="row"><span class="seg" id="heads">${[tx('media', 'average'), 1, 2, 3].map((t, i) => `<button data-h="${i}" aria-pressed="${S.head === i}">${i ? tx('testa ', 'head ') : ''}${t}</button>`).join('')}</span></div>
      <div class="maps">${d.attention.map((_, l) => `<button data-l="${l}" aria-pressed="${S.layer === l}"><canvas width="64" height="64"></canvas>layer ${l + 1}</button>`).join('')}</div></div></div>
      <h3>${tx('Lo stato di questa immagine', 'The state of this picture')}</h3>${vec(tx('192 numeri', '192 numbers'), '--real', 'z')}
      <p class="note">${tx('Verde acqua: positivo. Ruggine: negativo. Grigio: vicino a zero. I singoli numeri non hanno un nome.', 'Teal: positive. Rust: negative. Gray: near zero. The single numbers have no name.')}</p>
      <h3>${tx('Che cosa c\'è dentro', 'What is inside')}</h3>
      <p>${tx('Da quei numeri si può risalire a dove sono gli oggetti: il modello l\'ha imparato senza che nessuno glielo indicasse.', 'From those numbers you can work out where the objects are: the model learned it without anyone pointing it out.')}</p>
      ${table(['', tx('nella scena', 'in the scene'), tx('letto dai 192 numeri', 'read from the 192 numbers')], [...rows.map((n, i) => [n, num(s[i], 0), num(read[i], 0)]), ...(pusht() ? [[tx('blocco, angolo', 'block, angle'), num(s[4] * 180 / Math.PI, 0) + '°', num(read[4] * 180 / Math.PI, 0) + '°']] : [])])}
      <p class="note">${tx(`Unità della scena, larga ${S.world.size}. La lettura è nostra e non fa parte del modello: confronta lo stato con ${num(d.known, 0)} scene conosciute. ${d.linear.length ? `Anche una semplice formula lineare trova le posizioni, con correlazione tra ${num(Math.min(...d.linear), 2)} e ${num(Math.max(...d.linear), 3)} su scene nuove.` : ''}${fourroom() ? ' L\'oggetto di disturbo si legge male: il modello lo ricorda poco, vedi Gerarchia.' : ''}`, `Units of the scene, ${S.world.size} wide. The readout is ours and not part of the model: it compares the state with ${num(d.known, 0)} known scenes. ${d.linear.length ? `Even a plain linear formula finds the positions, with a correlation between ${num(Math.min(...d.linear), 2)} and ${num(Math.max(...d.linear), 3)} on new scenes.` : ''}${fourroom() ? ' The distractor reads poorly: the model hardly remembers it, see Hierarchy.' : ''}`)}</p>`;
    const paint = (cv, m) => drawFrame(cv, d.frame, c => { const top = Math.max(...m), q = cv.width / 16; c.fillStyle = 'rgba(10,16,24,.62)'; c.fillRect(0, 0, cv.width, cv.width); m.forEach((x, i) => { c.fillStyle = `rgba(255,120,190,${.85 * x / top})`; c.fillRect(i % 16 * q, (i >> 4) * q, q, q); }); });
    const show = () => { paint($('#big'), map(S.layer, S.head)); $$('.maps button', v).forEach((b, l) => { b.setAttribute('aria-pressed', l === S.layer); paint($('canvas', b), map(l, S.head)); }); $$('#heads button').forEach((b, i) => b.setAttribute('aria-pressed', i === S.head)); };
    $('.maps', v).onclick = e => { const b = e.target.closest('button'); if (b) { S.layer = +b.dataset.l; show(); } };
    $('#heads').onclick = e => { const b = e.target.closest('button'); if (b) { S.head = +b.dataset.h; show(); } };
    show(); strip($('#z'), d.z);
  },

  async action(v, ok) {
    const title = `<h2>${tx('Stesso passato, azioni diverse', 'Same past, different actions')}</h2><p>${tx('Qui si vede se il modello ha capito l\'effetto delle azioni: dalla stessa scena proviamo 16 direzioni e l\'immobilità, e confrontiamo dove arriva davvero la pallina con dove il modello la immagina.', 'Here you see whether the model understood what actions do: from the same scene we try 16 directions and standing still, and compare where the ball really ends up with where the model imagines it.')}</p>`;
    if (!S.moves.length) { v.innerHTML = title + needMoves(); return; }
    const t = Math.min(S.step, S.moves.length - 1), d = await api('action', request({ step: t })); if (!ok()) return;
    const gap = L => num(d.real.reduce((t, r, i) => t + Math.hypot(r[0] - L[i][0], r[1] - L[i][1]), 0) / d.real.length / S.world.size * 100) + '%', top = Math.max(...d.layers.flatMap(l => [l.att, l.mlp]));
    v.innerHTML = `${title}<div class="two"><div><canvas class="sq-c" id="rose" width="520" height="520" role="img" aria-label="${tx('Arrivi reali e immaginati', 'Real and imagined arrivals')}"></canvas>
      <div class="legend">${legend([['--real', tx('dove arriva davvero', 'where it really ends up')], ['--dream', tx('dove la immagina', 'where it is imagined'), 1]])}</div></div>
      <div>${stats([[gap(d.guess), tx('scarto medio dell\'arrivo immaginato', 'average gap of the imagined arrival')], [gap(d.read), tx('scarto se il modello vede l\'arrivo vero', 'gap if the model sees the true arrival')]])}
      <p class="note">${tx('In percentuale sulla larghezza della scena. Il secondo numero è il limite della nostra lettura: solo quello che lo supera è errore di immaginazione.', 'As a percentage of the scene width. The second number is the limit of our readout: only what exceeds it is an error of imagination.')}</p>
      <p class="note">${pusht() ? tx('In questo mondo il blocco non frena la pallina: è lei a spostarlo.', 'In this world the block does not slow the ball down: the ball moves the block.') : tx('Metti la pallina accanto al muro: le direzioni bloccate si accorciano sia nella realtà sia nell\'immaginazione.', 'Put the ball next to the wall: the blocked directions get shorter both in reality and in imagination.')}</p></div></div>
      <h3>${tx('Quale mossa spiega quello che è successo?', 'Which move explains what happened?')}</h3>
      <p>${tx(`La domanda al contrario. Il modello vede l'immagine prima e quella dopo la mossa ${t + 1}; per ogni mossa possibile misuriamo l'energia, cioè la distanza tra lo stato che predice e quello vero. Bassa: quella mossa spiega bene ciò che si vede.`, `The question in reverse. The model sees the picture before and after move ${t + 1}; for each possible move we measure the energy, the distance between the state it predicts and the true one. Low: that move explains well what you see.`)}</p>
      <div class="two"><div><canvas class="sq-c" id="why" width="510" height="510" role="img" aria-label="${tx('Energia di ogni mossa possibile', 'Energy of each possible move')}"></canvas><div id="why-scale" class="note" style="max-width:420px"></div></div>
      <div>${stats([[num(Math.hypot(...d.energy.done.map((x, i) => x - d.energy.best[i])) / d.energy.limit * 100, 0) + '%', tx('scarto tra la mossa fatta e quella con meno energia', 'gap between the move made and the one with the least energy')], ['×' + num(d.energy.median / Math.max(.01, Math.min(...d.energy.grid.filter(x => x != null))), 0), tx('energia di una mossa qualunque rispetto alla minima', 'energy of an ordinary move compared with the lowest')]])}
      <p class="note">${tx('Lo scarto è in percentuale sulla mossa più lunga possibile. Le mosse provate vanno diritte per 5 passi; della tua si segna la media.', 'The gap is a percentage of the longest possible move. The moves tried go straight for 5 steps; yours is marked by its average.')}</p></div></div>
      <div class="say">${tx('<b>Come leggerlo.</b> Il centro è stare fermi, il bordo è la mossa più lunga. Una valle stretta sulla tua mossa vuol dire che il modello ha legato azioni e conseguenze; una mappa piatta, che le ignora. Contro un muro la valle si allunga: mosse diverse portano allo stesso punto.', '<b>How to read it.</b> The center is standing still, the edge is the longest move. A narrow valley on your move means the model has linked actions and consequences; a flat map means it ignores them. Against a wall the valley stretches: different moves lead to the same place.')}</div>
      <h3>${tx(`Come entra la mossa ${t + 1}`, `How move ${t + 1} gets in`)}</h3>
      ${table([tx('passo', 'step'), 1, 2, 3, 4, 5], [[tx('orizzontale', 'horizontal'), ...d.moves.map(m => num(m[0], 2))], [tx('verticale', 'vertical'), ...d.moves.map(m => num(m[1], 2))]])}
      <p>${tx('I 5 passi, riportati alla scala usata in addestramento, diventano un vettore di 192 numeri:', 'The 5 steps, brought to the scale used in training, become a vector of 192 numbers:')}</p>${vec(tx('azione', 'action'), '--act', 'emb')}
      <h3>${tx('Quanto cambia lo stato in ogni layer del predictor', 'How much each predictor layer changes the state')}</h3>
      <p>${tx('L\'azione non entra come un token: regola quanto ogni layer sposta, amplifica e lascia passare.', 'The action does not enter as a token: it sets how much each layer shifts, amplifies and lets through.')}</p>
      <div class="legend">${legend([['--att', tx('attenzione', 'attention')], ['--mlp', 'MLP']])}</div>
      <div class="bars">${d.layers.map((l, i) => `<span>layer ${i + 1}</span><span><i style="--c:var(--att);width:${l.att / top * 100}%"></i><i style="--c:var(--mlp);width:${l.mlp / top * 100}%"></i></span><span class="mono">${num(l.att)}<br>${num(l.mlp)}</span>`).join('')}</div>`;
    drawFrame($('#rose'), d.frame, (c, k) => d.real.forEach((r, i) => {
      path(c, k, [d.at, r], css('--real'), [], 2, false); path(c, k, [r, d.guess[i]], css('--dream'), [3, 3], 1.5, false);
      [[r, '--real'], [d.guess[i], '--dream']].forEach(([p, col]) => { c.fillStyle = css(col); c.beginPath(); c.arc(p[0] * k, p[1] * k, 5, 0, 7); c.fill(); });
    }));
    const why = $('#why'), W = d.energy, c = why.getContext('2d'), q = why.width / W.n, spot = p => p.map(x => ((x / W.limit + 1) / 2 * (W.n - 1) + .5) * q);
    heat(why, $('#why-scale'), W, [tx('spiega bene: ', 'explains well: '), tx('non spiega: ', 'does not: '), tx('Cerchio: la mossa fatta. Croce: quella con meno energia.', 'Circle: the move made. Cross: the one with the least energy.')]);
    const [x, y] = spot(W.done), [u, w] = spot(W.best);
    [['#fff', 7], [css('--act'), 3.5]].forEach(([color, width]) => { c.strokeStyle = color; c.lineWidth = width; c.beginPath(); c.arc(x, y, 17, 0, 7); c.moveTo(u - 8, w - 8); c.lineTo(u + 8, w + 8); c.moveTo(u + 8, w - 8); c.lineTo(u - 8, w + 8); c.stroke(); });
    strip($('#emb'), d.embedding, Math.max(...d.embedding.map(Math.abs)) * .7);
  },

  async prediction(v) {
    const d = S.data, xs = S.moves.map((_, i) => i + 1);
    v.innerHTML = `<h2>${tx('Che cosa si aspetta il modello', 'What the model expects')}</h2>
      <p>${tx('Il modello vede solo la prima immagine e conosce le tue mosse. Tutto il resto lo immagina, e ogni mossa parte da quella immaginata prima.', 'The model sees only the first picture and knows your moves. It imagines all the rest, and each move starts from the one imagined before.')}</p>${needMoves()}
      ${xs.length ? `<div class="film big">${d.frames.map((_, i) => `<figure><canvas width="208" height="208" style="width:100%;display:block"></canvas>${i ? tx('mossa ', 'move ') + i : tx('vista', 'seen')}</figure>`).join('')}</div>
      <p class="note">${tx('Sotto: la scena reale. In viola: gli oggetti dove li immagina il modello, secondo la nostra lettura: una JEPA non disegna.', 'Below: the real scene. In purple: the objects where the model imagines them, according to our readout: a JEPA does not draw.')}</p>
      <h3>${tx('Quanto si allontana dalla realtà', 'How far it drifts from reality')}</h3><div id="c"></div>
      <div class="say">${tx('<b>Come leggerlo.</b> "Una mossa alla volta" riceve ogni volta le immagini vere; "immaginato" non le riceve più, e gli errori possono sommarsi. "Tutto fermo" è il confronto minimo: chi predice che non cambi nulla. Una predizione serve se sta sotto quella linea.', '<b>How to read it.</b> "One move at a time" gets the true pictures every time; "imagined" no longer does, and errors can add up. "Nothing moves" is the baseline: predicting that nothing changes. A prediction is useful if it stays below that line.')}</div>` : ''}`;
    if (!xs.length) return;
    $$('.film canvas', v).forEach((cv, i) => drawFrame(cv, d.frames[i], (c, k) => { if (i) outline(c, k, d.read_dream[i], css('--dream'), []); }));
    chart($('#c'), xs, [[tx('una mossa alla volta', 'one move at a time'), '--real', d.err_step], [tx('immaginato', 'imagined'), '--dream', d.err_dream], [tx('tutto fermo', 'nothing moves'), '--muted', d.still, 1]], tx('mossa', 'move'), tx('distanza dallo stato vero (0 = perfetto)', 'distance from the true state (0 = perfect)'));
  },

  async latent(v, ok) {
    const d = await api('latent', request({ seed: S.seed })); if (!ok()) return;
    const n = names().length;
    if (S.color == null || S.color >= n) { // start from the quantity most visible on the map
      const link = (a, b) => { const m = v => v.reduce((x, y) => x + y) / v.length, [p, q] = [m(a), m(b)], dot = (u, w) => u.reduce((t, x, i) => t + x * w[i], 0), x = a.map(v => v - p), y = b.map(v => v - q); return dot(x, y) ** 2 / dot(x, x) / dot(y, y); };
      const score = [...Array(n).keys()].map(i => [0, 1].reduce((t, j) => t + link(d.states.map(s => s[i]), d.map.map(p => p[j])), 0)); S.color = score.indexOf(Math.max(...score));
    }
    v.innerHTML = `<h2>${tx('La mappa che il modello si è costruito', 'The map the model built for itself')}</h2>
      <p>${tx('Ogni punto è una scena casuale. La posizione viene dai 192 numeri, il colore dalla scena: se il colore sfuma con ordine, il modello ha messo vicine le scene simili.', 'Each dot is a random scene. Its position comes from the 192 numbers, its color from the scene: if the color fades in order, the model placed similar scenes close together.')}</p>
      <div class="row"><label for="by">${tx('Colora per:', 'Color by:')}</label><select id="by">${names().map((t, i) => `<option value="${i}" ${i === S.color ? 'selected' : ''}>${t}</option>`).join('')}</select></div>
      <canvas id="map" width="1200" height="760" style="width:100%;max-width:820px;border:1px solid var(--line);border-radius:6px;background:var(--surface);display:block" role="img" aria-label="${tx('Mappa dello spazio latente', 'Map of the latent space')}"></canvas>
      <div class="legend"><span>0 <i style="width:90px;height:10px;border:0;border-radius:3px;margin:0 4px;background:linear-gradient(90deg,var(--line),var(--img),rgb(${mix(rgb(css('--img')), DARK.matches ? [255, 255, 255] : [0, 0, 40], .45)}))"></i> ${S.world.size}</span>${S.moves.length ? legend([['--act', tx('le tue mosse', 'your moves')], ['--dream', tx('immaginate', 'imagined'), 1]]) : ''}</div>
      <p class="note">${tx(`È un'ombra: due direzioni su 192, che mostrano il ${num((d.share[0] + d.share[1]) * 100, 0)}% delle differenze tra le scene. Punti vicini qui possono essere lontani nelle altre direzioni.`, `It is a shadow: two directions out of 192, showing ${num((d.share[0] + d.share[1]) * 100, 0)}% of the differences between scenes. Dots close here can be far apart in the other directions.`)}</p>
      <h3>${tx('Che cosa controlla SIGReg', 'What SIGReg checks')}</h3>
      <p>${tx('Prende direzioni a caso, guarda come si distribuiscono gli stati lungo ciascuna e li spinge verso una campana. In addestramento ne usa 1.024; qui ne vedi tre.', 'It takes random directions, looks at how the states spread along each one and pushes them towards a bell curve. In training it uses 1,024; here you see three.')}</p>
      <div class="two" id="bells"></div><div class="row"><button id="again">${tx('Altre direzioni', 'Other directions')}</button></div>
      <h3>${tx('Prova a farlo collassare', 'Try to make it collapse')}</h3>
      <div class="row"><span class="seg" id="where"><button data-b="" aria-pressed="${!S.before}">${tx('schiaccia gli stati', 'squeeze the states')}</button><button data-b="1" aria-pressed="${S.before}">${tx('schiaccia prima della BatchNorm', 'squeeze before BatchNorm')}</button></span></div>
      <p>${S.before ? tx('Tra l\'encoder e lo stato c\'è il projector, che contiene una BatchNorm. In addestramento lavora come un volume automatico: se l\'encoder si affievolisce, lei rialza il segnale. Qui schiacciamo ciò che esce dall\'encoder e guardiamo che cosa vede SIGReg, che controlla solo alla fine.', 'Between the encoder and the state sits the projector, which contains a BatchNorm. In training it works like an automatic volume knob: if the encoder fades, it turns the signal back up. Here we squeeze what leaves the encoder and look at what SIGReg sees, since it only checks at the end.') : tx('Schiaccia tutti gli stati verso lo stesso punto. L\'errore di predizione scende fino a zero: da solo premierebbe un modello che non distingue più nulla. SIGReg invece sale.', 'Squeeze all states towards the same point. The prediction error drops to zero: on its own it would reward a model that can no longer tell anything apart. SIGReg goes up instead.')}</p>
      <label class="turn" style="max-width:520px"><span>${tx('Schiacciamento', 'Squeeze')} <b class="mono" id="sq"></b></span><input type="range" id="squeeze" min="0" max="20" value="${S.squeeze}"></label><div id="col"></div>
      <p class="note">${S.before ? tx('SIGReg resta tranquillo quasi fino in fondo, anche se nell\'encoder le differenze tra le scene stanno sparendo: è un collasso nascosto. È una simulazione, questo modello non è collassato. SIGReg qui parte da un valore diverso perché la BatchNorm usa le medie di queste 128 scene, come in addestramento, e non quelle salvate.', 'SIGReg stays calm almost to the end, even though the differences between scenes are vanishing inside the encoder: a hidden collapse. It is a simulation, this model has not collapsed. SIGReg starts from a different value here because BatchNorm uses the averages of these 128 scenes, as in training, and not the saved ones.') : tx(`Totale = errore medio per numero + ${num(d.lambda, 2)} × SIGReg, come in addestramento. Con una campana perfetta SIGReg varrebbe circa ${num(d.ideal)}; qui parte da ${num(d.collapse[0][2])} perché le nostre scene casuali non sono distribuite come i dati di addestramento.`, `Total = average error per number + ${num(d.lambda, 2)} × SIGReg, as in training. With a perfect bell curve SIGReg would be about ${num(d.ideal)}; here it starts at ${num(d.collapse[0][2])} because our random scenes are not distributed like the training data.`)}</p>`;
    const cv = $('#map'), all = [...d.map, ...d.path, ...d.dream], lim = [0, 1].map(j => [Math.min(...all.map(p => p[j])), Math.max(...all.map(p => p[j]))]);
    const at = p => [30 + (p[0] - lim[0][0]) / (lim[0][1] - lim[0][0]) * (cv.width - 60), 30 + (p[1] - lim[1][0]) / (lim[1][1] - lim[1][0]) * (cv.height - 60)];
    const paint = () => {
      const c = cv.getContext('2d'), low = rgb(css('--line')), high = rgb(css('--img')); c.clearRect(0, 0, cv.width, cv.height);
      const deep = DARK.matches ? mix(high, [255, 255, 255], .45) : mix(high, [0, 0, 40], .45);
      d.map.forEach((p, i) => { const t = d.states[i][S.color] / S.world.size, [x, y] = at(p); c.fillStyle = `rgb(${t < .5 ? mix(low, high, t * 2) : mix(high, deep, t * 2 - 1)})`; c.beginPath(); c.arc(x, y, 7, 0, 7); c.fill(); });
      if (S.moves.length) { path(c, 1, d.path.map(at), css('--act'), [], 5); path(c, 1, d.dream.map(at), css('--dream'), [10, 7], 5); }
    };
    paint(); $('#by').onchange = e => { S.color = +e.target.value; paint(); };
    $('#bells').innerHTML = d.projections.map((p, j) => {
      const bins = Array(25).fill(0); p.forEach(x => { const b = Math.floor((x + 3.125) / .25); if (b >= 0 && b < 25) bins[b]++; });
      const top = .62, h = x => 110 - x / top * 100;
      return `<figure style="margin:0"><svg class="chart" viewBox="0 0 270 130" role="img" aria-label="${tx('Distribuzione lungo una direzione casuale', 'Distribution along a random direction')}">${bins.map((b, i) => { const y = h(Math.min(top, b / p.length / .25)); return `<rect x="${10 + i * 10}" y="${y}" width="8" height="${110 - y}" rx="2" fill="var(--img)" opacity=".65"/>`; }).join('')}
        <polyline style="--c:var(--err)" points="${Array.from({ length: 51 }, (_, i) => { const x = -3.125 + i * .125; return `${10 + i * 5},${h(Math.exp(-x * x / 2) / 2.5066)}`; }).join(' ')}"/><text x="135" y="126" text-anchor="middle">0</text></svg><figcaption class="note">${tx('distanza dalla campana: ', 'distance from the bell: ')}<b>${num(d.normality[j], 1)}</b></figcaption></figure>`;
    }).join('');
    $('#again').onclick = () => { S.seed++; draw(); };
    $('#where').onclick = e => { const b = e.target.closest('button'); if (b) { S.before = !!b.dataset.b; draw(); } };
    const squeeze = () => { if (S.before) { const [k, s, left] = d.hidden[S.squeeze]; $('#sq').textContent = num(k * 100, 0) + '%'; $('#col').innerHTML = stats([[num(100 - k * 100, 0) + '%', tx('differenze rimaste all\'uscita dell\'encoder', 'differences left as they leave the encoder')], [num(left * 100, 0) + '%', tx('differenze rimaste dopo il projector', 'differences left after the projector')], [num(s), 'SIGReg']]); return; }
      const [k, e, s] = d.collapse[S.squeeze]; $('#sq').textContent = num(k * 100, 0) + '%'; $('#col').innerHTML = stats([[num(e, 3), tx('errore di predizione', 'prediction error')], [num(s), 'SIGReg'], [e == null ? '–' : num(e + d.lambda * s, 2), tx('totale da ridurre', 'total to reduce')]]); };
    squeeze(); $('#squeeze').oninput = e => { S.squeeze = +e.target.value; squeeze(); };
  },

  async surprise(v, ok) {
    const kinds = { teleport: tx('la pallina si teletrasporta', 'the ball teleports'), ...(pusht() ? { block: tx('il blocco si teletrasporta', 'the block teleports') } : {}), color: tx('la pallina diventa arancione', 'the ball turns orange'), freeze: tx('l\'immagine si blocca per una mossa', 'the picture freezes for one move') };
    if (!kinds[S.event]) S.event = 'teleport';
    S.at = Math.max(1, Math.min(S.at, S.moves.length));
    const head = `<h2>${tx('Si accorge dell\'impossibile?', 'Does it notice the impossible?')}</h2><p>${tx('Un modello che conosce il mondo dovrebbe stupirsi quando succede qualcosa che non può succedere. La sorpresa è la distanza tra lo stato che si aspettava e quello che vede.', 'A model that knows the world should be surprised when something happens that cannot happen. Surprise is the distance between the state it expected and the one it sees.')}</p>`;
    if (!S.moves.length) { v.innerHTML = head + needMoves(); return; }
    const d = await api('surprise', request({ kind: S.event, step: S.at })); if (!ok()) return;
    const ratio = d.odd[S.at - 1] / Math.max(d.normal[S.at - 1], .01);
    v.innerHTML = `${head}<div class="row"><label for="ev">${tx('Che cosa succede:', 'What happens:')}</label><select id="ev">${Object.entries(kinds).map(([k, t]) => `<option value="${k}" ${k === S.event ? 'selected' : ''}>${t}</option>`).join('')}</select>
      <label for="when">${tx('alla mossa', 'at move')}</label><select id="when">${S.moves.map((_, i) => `<option ${i + 1 === S.at ? 'selected' : ''}>${i + 1}</option>`).join('')}</select></div>
      <div class="film big">${d.frames.map((f, i) => `<figure class="${i === S.at ? 'odd' : ''}"><img src="${f}" alt="">${i || tx('inizio', 'start')}</figure>`).join('')}</div>
      ${stats([[num(d.odd[S.at - 1], 0), tx('sorpresa in quel momento', 'surprise at that moment')], [num(d.normal[S.at - 1], 0), tx('sorpresa se non succede nulla di strano', 'surprise if nothing odd happens')], ['×' + num(ratio, ratio < 10 ? 1 : 0), tx('rapporto', 'ratio')]])}
      <div id="c"></div><p class="note">${tx('Gli autori riportano una sorpresa netta per il teletrasporto e più debole per il cambio di colore: il modello bada più alla fisica che all\'aspetto. Prova con la tua scena.', 'The authors report clear surprise for teleportation and weaker surprise for a color change: the model cares more about physics than looks. Try it with your scene.')}</p>`;
    chart($('#c'), d.odd.map((_, i) => i + 1), [[tx('con l\'evento', 'with the event'), '--err', d.odd], [tx('senza', 'without'), '--real', d.normal, 1]], tx('mossa', 'move'), tx('sorpresa (0 = se lo aspettava)', 'surprise (0 = expected)'));
    $('#ev').onchange = e => { S.event = e.target.value; draw(); }; $('#when').onchange = e => { S.at = +e.target.value; draw(); };
  },

  async whatif(v, ok) {
    const head = `<h2>${tx('E se avessi fatto un\'altra mossa?', 'What if you had made another move?')}</h2>
      <p>${tx('Una corrente che il modello non conosce spinge la pallina. Dopo una sola mossa il modello vede dove è finita davvero: ciò che non aveva previsto, il residuo, è la traccia della corrente. Lo sommiamo alla predizione di ogni altra mossa, senza riaddestrare nulla.', 'A current the model knows nothing about pushes the ball. After a single move the model sees where it really ended up: what it had not foreseen, the residual, is the trace of the current. We add it to the prediction of every other move, without any training.')}</p>`;
    if (!S.moves.length) { v.innerHTML = head + needMoves(); return; }
    const t = Math.min(S.step, S.moves.length - 1), d = await api('whatif', request({ step: t, push: S.push, way: S.way })); if (!ok()) return;
    const others = [...d.real.keys()].slice(1), mean = L => L.reduce((a, b) => a + b, 0) / L.length, gap = L => num(mean(others.map(i => Math.hypot(d.real[i][0] - L[i][0], d.real[i][1] - L[i][1]))) / S.world.size * 100) + '%';
    const turn = [...Array(9).keys()], by = L => turn.map(i => (L[i] + L[(16 - i) % 16]) / 2), focus = document.activeElement?.id;
    v.innerHTML = `${head}<div class="knobs" style="max-width:520px"><label>${tx('Forza della corrente', 'Strength of the current')} <b id="push-v">${S.push}%</b><input type="range" id="push" min="0" max="100" step="10" value="${S.push}"></label><label>${tx('Direzione', 'Direction')} <b id="way-v">${S.way}°</b><input type="range" id="way" min="0" max="345" step="15" value="${S.way}"></label></div>
      <div class="two"><div><canvas class="sq-c" id="fan" width="560" height="560" role="img" aria-label="${tx('Arrivi reali e predetti delle 16 mosse', 'Real and predicted arrivals of the 16 moves')}"></canvas>
      <div class="legend">${legend([['--act', tx('mossa fatta', 'move made')], ['--real', tx('dove arriverebbe davvero', 'where it would really end up')], ['--muted', tx('solo predizione', 'prediction only'), 1], ['--dream', tx('predizione + residuo', 'prediction + residual')]])}</div></div>
      <div>${stats([[gap(d.plain), tx('scarto medio, solo predizione', 'average gap, prediction only')], [gap(d.fixed), tx('scarto medio con il residuo', 'average gap with the residual')], [others.filter(i => d.err_fixed[i] < d.err_plain[i]).length + '/15', tx('mosse in cui il residuo avvicina allo stato vero', 'moves where the residual gets closer to the true state')]])}
      <p class="note">${tx(`L'ingrandimento mostra la zona intorno alla pallina; la freccia bianca è la corrente. Le 15 alternative partono dalla direzione della mossa ${t + 1}, tutte al 60% della forza. Gli scarti sono in percentuale sulla larghezza della scena e comprendono l'errore della nostra lettura.`, `The close-up shows the area around the ball; the white arrow is the current. The 15 alternatives start from the direction of move ${t + 1}, all at 60% strength. Gaps are a percentage of the scene width and include the error of our readout.`)}</p></div></div>
      <h3>${tx('Fin dove vale il residuo', 'How far the residual holds')}</h3><div id="c"></div>
      <div class="say">${pusht() ? tx('<b>Come leggerlo.</b> Lontano dal blocco il residuo di solito aiuta. Se invece la mossa fatta urta il blocco, come nell\'esempio iniziale, il residuo contiene anche la spinta data al blocco, che nelle altre mosse non c\'è: sommarlo spesso peggiora le cose. Allontana un po\' la pallina dal blocco e confronta: oltre un terzo della scena, però, la nostra lettura delle posizioni non è più affidabile, e conta solo il grafico.', '<b>How to read it.</b> Away from the block the residual usually helps. But if the move made hits the block, as in the starting example, the residual also contains the push given to the block, which the other moves lack: adding it often makes things worse. Drag the ball a little away from the block and compare: beyond a third of the scene, though, our readout of the positions is no longer reliable, and only the chart counts.')
        : fourroom() ? tx('<b>Come leggerlo.</b> Qui di solito il residuo aiuta quasi in ogni direzione, di più per le mosse simili a quella fatta. Contro un muro può smettere di valere: la corrente non sposta più la pallina allo stesso modo.', '<b>How to read it.</b> Here the residual usually helps in almost every direction, more for moves similar to the one made. Against a wall it can stop working: the current no longer shifts the ball in the same way.')
        : tx('<b>Come leggerlo.</b> In questo mondo il trucco di solito fallisce, anche lontano dai muri. Sommare il residuo funziona solo se la stessa spinta lascia la stessa traccia nello stato ovunque; qui la traccia cambia già a poca distanza. Prova FourRoom per vedere il caso opposto.', '<b>How to read it.</b> In this world the trick usually fails, even far from the walls. Adding the residual works only if the same push leaves the same trace in the state everywhere; here the trace changes within a short distance. Try FourRoom for the opposite case.')}</div>
      <p class="note">${tx('Metodo: "Counterfactual World Models" (arXiv:2611.24778). Con 0° il residuo azzera l\'errore per costruzione: è la mossa già vista.', 'Method: "Counterfactual World Models" (arXiv:2611.24778). At 0° the residual cancels the error by construction: it is the move already seen.')}</p>`;
    chart($('#c'), turn.map(i => num(i * 22.5, i % 2 ? 1 : 0) + '°'), [[tx('solo predizione', 'prediction only'), '--muted', by(d.err_plain), 1], [tx('predizione + residuo', 'prediction + residual'), '--dream', by(d.err_fixed)]], tx('angolo rispetto alla mossa fatta', 'angle from the move made'), tx('distanza dallo stato vero (0 = perfetto)', 'distance from the true state (0 = perfect)'));
    const cv = $('#fan'), c = cv.getContext('2d'), far = Math.max(...[...d.real, ...d.plain, ...d.fixed].map(p => Math.max(Math.abs(p[0] - d.at[0]), Math.abs(p[1] - d.at[1])))) * 1.25, k = cv.width / far / 2, at = p => [(p[0] - d.at[0] + far) * k, (p[1] - d.at[1] + far) * k];
    const pic = await image(d.frame); if (!ok()) return;
    const u = pic.width / S.world.size; c.fillStyle = '#fff'; c.fillRect(0, 0, cv.width, cv.width);
    c.globalAlpha = .35; c.drawImage(pic, (d.at[0] - far) * u, (d.at[1] - far) * u, 2 * far * u, 2 * far * u, 0, 0, cv.width, cv.width); c.globalAlpha = 1;
    d.real.forEach((r, i) => {
      path(c, 1, [at(d.at), at(r)], css(i ? '--real' : '--act'), [], i ? 1.5 : 4, false);
      path(c, 1, [at(r), at(d.plain[i])], css('--muted'), [3, 3], 1.5, false); path(c, 1, [at(r), at(d.fixed[i])], css('--dream'), [], 1.5, false);
      [[r, i ? '--real' : '--act', 6], [d.plain[i], '--muted', 4], [d.fixed[i], '--dream', 5]].forEach(([p, color, size]) => { c.fillStyle = css(color); c.beginPath(); c.arc(...at(p), size, 0, 7); c.fill(); });
    });
    if (S.push) { // the current, in a corner
      const w = S.way * Math.PI / 180, l = 14 + S.push * .2, tipAt = [48 + Math.cos(w) * l, 48 + Math.sin(w) * l], wing = a => [tipAt[0] - Math.cos(w + a) * 11, tipAt[1] - Math.sin(w + a) * 11];
      c.fillStyle = '#24566a'; c.beginPath(); c.arc(48, 48, 42, 0, 7); c.fill();
      path(c, 1, [[48 - Math.cos(w) * l, 48 - Math.sin(w) * l], tipAt], '#fff', [], 4, false); path(c, 1, [wing(.6), tipAt, wing(-.6)], '#fff', [], 4, false);
    }
    [['push', '%'], ['way', '°']].forEach(([id, unit]) => { const x = $('#' + id); x.oninput = () => { $(`#${id}-v`).textContent = x.value + unit; }; x.onchange = () => { S[id] = +x.value; draw(); }; });
    if (['push', 'way'].includes(focus)) $('#' + focus).focus();
  },

  async energy(v, ok) {
    const two = pusht() || fourroom(); if (!two) S.what = 'agent';
    const what = S.what === 'block' ? fourroom() ? tx('la pallina blu', 'the blue ball') : tx('il blocco', 'the block') : tx('la pallina', 'the ball');
    v.innerHTML = `<h2>${tx('Quanto manca all\'obiettivo, secondo il modello', 'How far the goal is, according to the model')}</h2>
      <p>${tx(`LeCun chiama energia un numero basso quando le cose vanno bene insieme. Qui è la distanza tra lo stato di una scena e quello dell'obiettivo. Spostiamo ${what} in ogni punto e misuriamo.`, `LeCun calls energy a number that is low when things fit together. Here it is the distance between the state of a scene and the state of the goal. We move ${what} to every point and measure.`)}</p>
      ${two ? `<div class="row"><span class="seg" id="what"><button data-w="agent" aria-pressed="${S.what === 'agent'}">${tx('sposta la pallina', 'move the ball')}</button><button data-w="block" aria-pressed="${S.what === 'block'}">${fourroom() ? tx('sposta la pallina blu', 'move the blue ball') : tx('sposta il blocco', 'move the block')}</button></span></div>` : ''}
      <canvas class="sq-c" id="heat" width="560" height="560" style="max-width:520px" role="img" aria-label="${tx('Mappa dell\'energia', 'Energy map')}"></canvas><div id="scale" class="note">${tx('Calcolo di 256 scene…', 'Computing 256 scenes…')}</div>
      <div class="say">${pusht() ? tx('<b>Che cosa osservare.</b> Sposta il blocco: se una valle scende verso l\'obiettivo, basta seguirla. Dove la mappa è piatta, il modello sa che l\'obiettivo è lontano ma non da che parte andare.', '<b>What to look for.</b> Move the block: if a valley slopes down to the goal, following it is enough. Where the map is flat, the model knows the goal is far but not which way to go.') : tx('<b>Che cosa osservare.</b> In questo mondo la valle è un pozzo stretto: quasi ovunque l\'obiettivo sembra ugualmente lontano. Chi non ci passa sopra con l\'immaginazione non sa da che parte andare. Prova un obiettivo lontano nella scheda Pianificazione.', '<b>What to look for.</b> In this world the valley is a narrow well: almost everywhere the goal looks equally far. Unless imagination happens to cross it, there is no hint of which way to go. Try a faraway goal in the Planning tab.')}</div>`;
    if (two) $('#what').onclick = e => { const b = e.target.closest('button'); if (b) { S.what = b.dataset.w; draw(); } };
    const d = await api('energy', request({ what: S.what })); if (!ok()) return;
    const cv = $('#heat'), c = cv.getContext('2d'), k = cv.width / S.world.size;
    heat(cv, $('#scale'), d, [tx('vicino: ', 'near: '), tx('lontano: ', 'far: '), tx('Contorno verde: l\'obiettivo. Grigio: fuori portata.', 'Green outline: the goal. Gray: out of reach.')]);
    outline(c, k, S.goal, '#fff', []); outline(c, k, S.goal, css('--goal'), [6, 4]);
  },

  async plan(v) {
    const P = S.plan, knob = (k, t, lo, hi, step, help) => `<label>${t} <b>${P[k]}</b><input type="range" data-k="${k}" min="${lo}" max="${hi}" step="${step}" value="${P[k]}"><small>${help}</small></label>`;
    v.innerHTML = `<h2>${tx('Immaginare prima di agire', 'Imagine before acting')}</h2>
      <p>${tx('Nessuno ha insegnato al modello a raggiungere un obiettivo. Gli mostriamo l\'immagine finale; lui immagina centinaia di sequenze di azioni, tiene le migliori, ne prova altre simili e poi agisce.', 'Nobody taught the model to reach a goal. We show it the final picture; it imagines hundreds of action sequences, keeps the best ones, tries others like them and then acts.')}</p>
      <div class="knobs">${knob('samples', tx('Futuri per giro', 'Futures per round'), 40, 600, 20, tx('Quante sequenze immagina ogni volta.', 'How many sequences it imagines each time.'))}${knob('rounds', tx('Giri', 'Rounds'), 1, 60, 1, tx('Quante volte affina il piano.', 'How many times it refines the plan.'))}${knob('horizon', tx('Orizzonte', 'Horizon'), 1, 8, 1, tx('Mosse immaginate; ognuna dura 5 passi.', 'Imagined moves; each lasts 5 steps.'))}${knob('attempts', tx('Piani', 'Plans'), 1, 5, 1, tx('Quante volte può guardare e ripianificare.', 'How many times it can look and plan again.'))}</div>
      <div class="row"><button class="primary" id="go">${tx('Pianifica e agisci', 'Plan and act')}</button><button id="stop" disabled>Stop</button><button id="far">${tx('Esempio: obiettivo lontano', 'Example: faraway goal')}</button><button id="near">${tx('Esempio: obiettivo vicino', 'Example: nearby goal')}</button></div>
      <div id="result" class="say" aria-live="polite">${tx('Sposta partenza e obiettivo sulla scena a destra, poi avvia.', 'Move start and goal on the scene on the right, then start.')}</div>
      <div class="two"><div><canvas class="sq-c" id="arena" width="520" height="520" role="img" aria-label="${tx('Futuri immaginati', 'Imagined futures')}"></canvas>
      <div class="legend">${legend([['--dream', tx('futuri immaginati', 'imagined futures')], ['--real', tx('percorso reale', 'real path')], ['--goal', tx('obiettivo', 'goal')]])}</div></div>
      <div id="c"></div></div><div class="film" id="run"></div>
      <p class="note">${tx('Il traguardo è quello degli autori: ', 'Success is defined as the authors do: ')}${pusht() ? tx('pallina e blocco a meno di 20 unità in totale, angolo entro 20°.', 'ball and block within 20 units overall, angle within 20°.') : tx('pallina a meno di 16 unità.', 'ball within 16 units.')} ${fourroom() ? tx('Qui decide solo il livello 1: per il piano a tre livelli vai in Costruisci.', 'Here level 1 decides alone: for the three-level plan go to Build.') : tx('I valori iniziali sono quelli del codice pubblicato dagli autori.', 'The initial values are those of the code published by the authors.')} ${tx('Ogni avvio estrae futuri diversi: ripetendo, l\'esito può cambiare. I percorsi immaginati sono quelli della pallina, secondo la nostra lettura.', 'Each run draws different futures: repeating, the outcome can change. The imagined paths are the ball\'s, according to our readout.')}</p>`;
    $$('[data-k]', v).forEach(i => { i.oninput = () => { P[i.dataset.k] = +i.value; $('b', i.parentNode).textContent = i.value; }; });
    const preset = (s, g) => () => { S.start = s; S.goal = g; S.edit = 'start'; refresh(); };
    $('#near').onclick = preset([...S.world.start], [...S.world.goal]);
    $('#far').onclick = pusht() ? preset([90, 90, 150, 150, 2.4, 0, 0], [400, 420, 380, 340, .4, 0, 0]) : fourroom() ? preset([60, 60, 60, 180], [170, 170, 60, 180]) : preset([50, 180], [185, 185]);
    const goalOn = (c, k) => outline(c, k, S.goal, css('--goal'), []);
    drawFrame($('#arena'), S.data.frames[0], goalOn);
    $('#go').onclick = async () => {
      const me = view, stop = S.stop = new AbortController(), best = [], elite = [], trail = [S.start.slice(0, 2)], run = [], say = t => { $('#result').innerHTML = t; };
      let frame = S.data.frames[0], first = null, last = null, hoped = null, attempt = 0;
      $('#go').disabled = $('#near').disabled = $('#far').disabled = true; $('#stop').disabled = false; warn(); $('#run').innerHTML = '';
      try {
        for await (const e of lines('plan', request({ ...P, seed: S.luck++ }), stop.signal)) {
          if (me !== view) return stop.abort();
          if (e.start) { frame = e.start; first = e.energy; if (e.done) say(tx('La partenza è già sull\'obiettivo.', 'The start is already at the goal.')); }
          if (e.round) {
            if (e.attempt !== attempt) { attempt = e.attempt; best.length = elite.length = 0; }
            hoped = e.best; best.push(e.best); elite.push(e.all);
            say(tx(`Piano ${attempt + 1}, giro ${e.round} di ${P.rounds}: ${num(P.samples * e.round, 0)} futuri immaginati.`, `Plan ${attempt + 1}, round ${e.round} of ${P.rounds}: ${num(P.samples * e.round, 0)} futures imagined.`));
            drawFrame($('#arena'), frame, (c, k) => { c.globalAlpha = .3; e.paths.slice(1).forEach(p => path(c, k, p, css('--dream'), [], 1.5, false)); c.globalAlpha = 1; path(c, k, e.paths[0], css('--dream'), [], 3); path(c, k, trail, css('--real'), [], 3, false); goalOn(c, k); });
            chart($('#c'), best.map((_, i) => i + 1), [[tx('futuro migliore', 'best future'), '--dream', best], [tx('media dei futuri', 'average future'), '--muted', elite, 1]], tx('giro', 'round'), tx('distanza immaginata dall\'obiettivo', 'imagined distance from the goal'));
          }
          if (e.trail) {
            trail.push(...e.trail.map(s => s.slice(0, 2))); frame = e.frame; last = e.energy; run.push(e);
            say(tx(`Agisce: ${e.moves} passi fatti.`, `Acting: ${e.moves} steps made.`));
            drawFrame($('#arena'), frame, (c, k) => { path(c, k, trail, css('--real'), [], 3, false); goalOn(c, k); });
            $('#run').innerHTML = run.map(r => `<figure><img src="${r.frame}" alt="">${r.moves}</figure>`).join('');
          }
          if (e.end && run.length) say(e.done ? tx(`<b>Obiettivo raggiunto</b> in ${e.moves} passi. Energia da ${num(first, 0)} a ${num(last, 0)}.`, `<b>Goal reached</b> in ${e.moves} steps. Energy from ${num(first, 0)} to ${num(last, 0)}.`)
            : tx(`<b>Non raggiunto</b> dopo ${e.moves} passi. Energia da ${num(first, 0)} a ${num(last, 0)}; nell'ultimo piano il modello si aspettava ${num(hoped, 0)}. `, `<b>Not reached</b> after ${e.moves} steps. Energy from ${num(first, 0)} to ${num(last, 0)}; in the last plan the model expected ${num(hoped, 0)}. `) + (hoped < last / 2 ? tx('Era convinto di arrivare: la ricerca ha trovato azioni che funzionano solo nella sua immaginazione. Capita quando la predizione sbaglia e il piano ne approfitta.', 'It was convinced it would get there: the search found actions that work only in its imagination. It happens when the prediction is wrong and the plan takes advantage of it.') : tx('Nessun futuro immaginato arrivava vicino: prova ad aumentare orizzonte o piani.', 'No imagined future came close: try a longer horizon or more plans.')));
        }
      } catch (e) { if (me === view) { warn(e); if (e.name === 'AbortError') say(tx('Interrotto.', 'Stopped.')); } }
      if (me === view) { $('#go').disabled = $('#near').disabled = $('#far').disabled = false; $('#stop').disabled = true; }
    };
    $('#stop').onclick = () => S.stop?.abort();
  },

  async hierarchy(v, ok) {
    const d = await api('hierarchy', request()); if (!ok()) return;
    const far = [5, 10, 20], w = e => 100 * e / S.world.size, ball = l => (l.error[0] + l.error[1]) / 2, blue = l => (l.error[2] + l.error[3]) / 2, chance = (d.chance[2] + d.chance[3]) / 2;
    v.innerHTML = `<h2>${tx('Tre modelli, uno sopra l\'altro', 'Three models, one on top of the other')}</h2>
      <p>${tx('Un modello che immagina 5 passi alla volta deve sommare molte predizioni per arrivare lontano, e gli errori si sommano. H-JEPA aggiunge due livelli: ognuno guarda solo lo stato del livello sotto e fa passi lunghi il doppio.', 'A model that imagines 5 steps at a time must chain many predictions to get far, and errors add up. H-JEPA adds two levels: each looks only at the state of the level below and takes strides twice as long.')}</p>
      <div class="three">${d.levels.map((l, i) => `<figure><h3>${tx('Livello', 'Level')} ${i + 1}</h3><canvas class="sq-c" width="420" height="420" role="img" aria-label="${tx('Predizioni del livello', 'Predictions of level')} ${i + 1}"></canvas><figcaption class="note">${tx(`Una predizione = ${far[i]} passi.`, `One prediction = ${far[i]} steps.`)} ${l.guess.length ? tx(`Predizioni sulle tue mosse: ${l.guess.length}.`, `Predictions along your moves: ${l.guess.length}.`) : tx(`Servono almeno ${2 ** i} mosse.`, `At least ${2 ** i} moves are needed.`)}</figcaption></figure>`).join('')}</div>
      <div class="legend">${legend([['--real', tx('dove arriva davvero', 'where it really ends up')], ['--dream', tx('dove il livello la predice', 'where the level predicts it'), 1]])}</div>
      <h3>${tx('Che cosa ricorda ogni livello', 'What each level remembers')}</h3>
      <p>${tx('La pallina rossa è quella che si comanda. Quella blu va per conto suo e ogni tanto salta altrove: nessuno può prevederla. Proviamo a leggere la posizione di entrambe dallo stato di ogni livello.', 'The red ball is the one under control. The blue one goes its own way and now and then jumps elsewhere: nobody can predict it. Let us try to read the position of both from the state of each level.')}</p>
      ${table(['', tx('errore sulla pallina rossa', 'error on the red ball'), tx('errore su quella blu', 'error on the blue one')], [...d.levels.map((l, i) => [tx('Livello ', 'Level ') + (i + 1), num(w(ball(l)), 1) + '%', num(w(blue(l)), 1) + '%']), [tx('tirando a indovinare', 'just guessing'), num(w((d.chance[0] + d.chance[1]) / 2), 1) + '%', num(w(chance), 1) + '%']])}
      <div class="say">${tx('<b>Che cosa osservare.</b> Tutti i livelli sanno dov\'è la pallina rossa. Quella blu invece svanisce salendo: ciò che non si può prevedere non serve a pianificare. Una JEPA può permettersi di dimenticarlo, un modello che disegna ogni pixel no.', '<b>What to look for.</b> Every level knows where the red ball is. The blue one instead fades going up: what cannot be predicted does not help planning. A JEPA can afford to forget it, a model that draws every pixel cannot.')}</div>
      <p class="note">${tx('Errore medio in percentuale sulla larghezza della scena, su scene tenute da parte. La lettura è nostra: un errore alto dice che l\'informazione è difficile da ritrovare, non che manchi del tutto. Le azioni dei livelli 2 e 3 sono 4 numeri imparati, che riassumono un tratto di strada.', 'Average error as a percentage of the scene width, on scenes kept aside. The readout is ours: a high error says the information is hard to find, not that it is completely missing. The actions of levels 2 and 3 are 4 learned numbers, which sum up a stretch of road.')}</p>`;
    $$('.three canvas', v).forEach((cv, i) => drawFrame(cv, d.frames[0], (c, k) => { const l = d.levels[i], at = d.states.filter((_, j) => j % l.every === 0); path(c, k, at, css('--real'));
      l.guess.forEach((g, j) => { path(c, k, [at[j], g], css('--dream'), [6, 4], 2, false); c.fillStyle = css('--dream'); c.beginPath(); c.arc(g[0] * k, g[1] * k, 5, 0, 7); c.fill(); }); }));
  },

  async build(v) {
    const w = S.world, L = S.layout ||= { doors: [...w.doors], blocks: [], middle: true, distractor: true }, tools = { move: tx('Sposta', 'Move'), wall: tx('Muro', 'Wall'), goal: tx('Obiettivo', 'Goal'), erase: tx('Togli', 'Remove') };
    S.tool ||= 'move'; S.goals ||= []; S.levels ||= 3;
    const HELP = { move: tx('Trascina pallina, porte, muri o obiettivi.', 'Drag the ball, doors, walls or goals.'), wall: tx('Trascina per disegnare un muro. Al massimo 8.', 'Drag to draw a wall. At most 8.'), goal: tx('Clicca per aggiungere un obiettivo. Al massimo 5: li raggiunge in ordine.', 'Click to add a goal. At most 5: it reaches them in order.'), erase: tx('Clicca un muro o un obiettivo per toglierlo, una porta per chiuderla o riaprirla.', 'Click a wall or a goal to remove it, a door to close or reopen it.') };
    v.innerHTML = `<h2>${tx('Costruisci uno spazio e guardalo muoversi', 'Build a space and watch it move')}</h2>
      <p>${tx('Disegna muri, sposta le porte, metti uno o più obiettivi. Poi il modello fa tutto da solo: guarda, immagina, fa 10 passi, guarda di nuovo.', 'Draw walls, move the doors, set one or more goals. Then the model does everything on its own: it looks, imagines, takes 10 steps, looks again.')}</p>
      <div class="yard"><div><canvas id="yard" width="896" height="896" role="img" aria-label="${tx('Lo spazio da costruire', 'The space to build')}"></canvas>
      <div class="legend" id="yl"></div></div><div>
      <h3>${tx('Costruisci', 'Build')}</h3><span class="seg wrap" id="tools">${Object.entries(tools).map(([k, t]) => `<button data-t="${k}">${t}</button>`).join('')}</span><p class="note" id="help"></p>
      <label class="check"><input type="checkbox" id="middle" ${L.middle ? 'checked' : ''}> ${tx('muri tra le stanze', 'walls between rooms')}</label>
      ${fourroom() ? `<label class="check"><input type="checkbox" id="blue" ${L.distractor ? 'checked' : ''}> ${tx('pallina blu di disturbo', 'blue distracting ball')}</label>` : ''}
      <div class="row"><button id="maze">${tx('Esempio con ostacoli', 'Example with obstacles')}</button><button id="plain">${tx('Spazio originale', 'Original space')}</button></div>
      <h3>${tx('Fallo muovere', 'Make it move')}</h3>
      ${fourroom() ? `<div class="row"><span class="note">${tx('Pianifica con', 'Plan with')}</span><span class="seg" id="lev"><button data-l="3">${tx('3 livelli', '3 levels')}</button><button data-l="1">${tx('1 livello', '1 level')}</button></span></div>` : ''}
      <div class="row"><button class="primary" id="run">${tx('Avvia', 'Start')}</button><button id="halt" disabled>Stop</button></div>
      <div class="say" id="news" aria-live="polite">${tx('Senza obiettivi ne sceglie tre a caso.', 'With no goals it picks three at random.')}</div><div id="score"></div>
      <h3>${tx('Quanto gli è familiare', 'How familiar it is')}</h3>
      <p class="note">${tx('Il modello ha imparato in un solo tipo di spazio. Più ti allontani, più immagina male.', 'The model learned in a single kind of space. The further you go from it, the worse it imagines.')}</p>
      <button id="gauge">${tx('Misura', 'Measure')}</button><div id="known" aria-live="polite"></div></div></div>
      <p class="note">${tx('Il traguardo è a 16 unità dall\'obiettivo, come nelle prove degli autori.', 'Success is within 16 units of the goal, as in the authors\' tests.')} ${fourroom() ? tx('Ha 210 passi per obiettivo, con i loro orizzonti. Gli autori migliorano i piani con i gradienti; qui la ricerca estrae e seleziona, quindi i risultati non sono confrontabili con i loro.', 'It has 210 steps per goal, with their horizons. The authors improve plans with gradients; here the search draws and selects, so results are not comparable with theirs.') : tx('Ha 100 passi per obiettivo.', 'It has 100 steps per goal.')} ${tx('Lo spazio costruito vale anche nelle altre schede. I percorsi immaginati vengono dalla nostra lettura.', 'The space you build is used in the other tabs too. Imagined paths come from our readout.')}</p>`;
    const cv = $('#yard'), c = cv.getContext('2d'), k = cv.width / 224, old = S.shut ||= {}, doorAt = i => i < 2 ? [112, L.doors[i] ?? old[i]] : [L.doors[i] ?? old[i], 112];
    let busy = false, draft = null, drag = null;
    const flags = () => S.goals.forEach((g, i) => { c.strokeStyle = c.fillStyle = css('--goal'); c.lineWidth = 3; c.beginPath(); c.arc(g[0] * k, g[1] * k, 8 * k, 0, 7); c.stroke(); c.font = `700 ${7 * k}px system-ui`; c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillText(i + 1, g[0] * k, g[1] * k); });
    const paint = () => { // the same drawing the model will see, plus the goals
      const box = (x, y, a, b, col = '#000') => { c.fillStyle = col; c.fillRect(x * k, y * k, (a - x) * k, (b - y) * k); };
      const ball = (p, col) => { const r = pusht() ? 0 : fourroom() ? 3.5 : 7, g = c.createRadialGradient(p[0] * k, p[1] * k, 0, p[0] * k, p[1] * k, r * 2.6 * k); g.addColorStop(0, col); g.addColorStop(.35, col + 'b0'); g.addColorStop(1, col + '00'); c.fillStyle = g; c.beginPath(); c.arc(p[0] * k, p[1] * k, r * 2.6 * k, 0, 7); c.fill(); };
      box(0, 0, 224, 224, '#fff');
      if (L.middle) { box(107, 0, 118, 224); if (fourroom()) box(0, 107, 224, 118); L.doors.forEach((d, i) => { if (d != null) i < 2 ? box(107, d - w.half, 118, d + w.half + 1, '#fff') : box(d - w.half, 107, d + w.half + 1, 118, '#fff'); else { const [x, y] = doorAt(i); c.fillStyle = '#fff'; c.font = `600 ${8 * k}px system-ui`; c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillText('×', x * k + k / 2, y * k); } }); }
      [...L.blocks, ...(draft ? [draft] : [])].forEach(b => box(Math.min(b[0], b[2]), Math.min(b[1], b[3]), Math.max(b[0], b[2]), Math.max(b[1], b[3]), '#000'));
      for (const [x, y, a, b] of [[10, 0, 14, 224], [210, 0, 214, 224], [0, 10, 224, 14], [0, 210, 224, 214]]) box(x, y, a, b);
      if (fourroom() && L.distractor) ball(S.start.slice(2), '#0072b2'); ball(S.start, '#ff0000'); flags();
    };
    const tidy = () => { $$('#tools button').forEach(b => b.setAttribute('aria-pressed', b.dataset.t === S.tool)); $$('#lev button').forEach(b => b.setAttribute('aria-pressed', +b.dataset.l === S.levels)); $('#help').textContent = HELP[S.tool]; cv.style.cursor = S.tool === 'move' ? 'grab' : 'crosshair'; $('#yl').innerHTML = legend([['--goal', tx('obiettivi', 'goals')]]); };
    const changed = () => { S.dirty = true; $('#known').innerHTML = ''; paint(); };
    const at = e => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) / r.width * 224, (e.clientY - r.top) / r.height * 224]; };
    const near = (p, q, r) => q[0] != null && q[1] != null && Math.hypot(p[0] - q[0], p[1] - q[1]) < r, inside = (p, b) => p[0] > b[0] - 2 && p[0] < b[2] + 2 && p[1] > b[1] - 2 && p[1] < b[3] + 2;
    const clamp = (x, a = 22, b = 202) => Math.min(b, Math.max(a, x)), limits = i => fourroom() ? i % 2 ? [134, 193] : [31, 90] : [30, 194]; // the server checks again
    const pick = p => { const g = S.goals.findIndex(q => near(p, q, 11)), d = L.middle ? L.doors.findIndex((_, i) => near(p, doorAt(i), 13)) : -1, b = L.blocks.findIndex(b => inside(p, b)); return near(p, S.start, 12) ? ['start', 0] : g >= 0 ? ['goal', g] : fourroom() && L.distractor && near(p, S.start.slice(2), 9) ? ['blue', 0] : b >= 0 ? ['block', b] : d >= 0 ? ['door', d] : null; };
    cv.onpointerdown = e => {
      if (busy) return; const p = at(e), hit = pick(p);
      if (S.tool === 'wall') { if (L.blocks.length < 8) { draft = [...p, ...p]; cv.setPointerCapture(e.pointerId); } return; }
      if (S.tool === 'goal') { if (S.goals.length < 5) S.goals.push(p.map(x => clamp(x))); return paint(); }
      if (!hit) return;
      const [kind, i] = hit;
      if (S.tool === 'move') { drag = { kind, i, from: p, block: kind === 'block' && [...L.blocks[i]] }; return cv.setPointerCapture(e.pointerId); }
      if (kind === 'goal') { S.goals.splice(i, 1); return paint(); }
      if (kind === 'block') L.blocks.splice(i, 1);
      if (kind === 'door') { if (L.doors[i] == null) L.doors[i] = old[i] ?? w.doors[i]; else { old[i] = L.doors[i]; L.doors[i] = null; } }
      changed();
    };
    cv.onpointermove = e => {
      const p = at(e);
      if (draft) { draft[2] = clamp(p[0], 14, 210); draft[3] = clamp(p[1], 14, 210); return paint(); }
      if (!drag) return;
      const { kind, i, from, block } = drag;
      if (kind === 'start') S.start.splice(0, 2, clamp(p[0]), clamp(p[1]));
      if (kind === 'blue') S.start.splice(2, 2, clamp(p[0]), clamp(p[1]));
      if (kind === 'goal') S.goals[i] = p.map(x => clamp(x));
      if (kind === 'door' && L.doors[i] != null) L.doors[i] = Math.round(clamp(p[i < 2 ? 1 : 0], ...limits(i)));
      if (kind === 'block') { const dx = clamp(p[0] - from[0], 14 - block[0], 210 - block[2]), dy = clamp(p[1] - from[1], 14 - block[1], 210 - block[3]); L.blocks[i] = [block[0] + dx, block[1] + dy, block[2] + dx, block[3] + dy]; }
      paint();
    };
    cv.onpointerup = cv.onpointercancel = () => {
      if (draft) { const b = [Math.min(draft[0], draft[2]), Math.min(draft[1], draft[3]), Math.max(draft[0], draft[2]), Math.max(draft[1], draft[3])]; draft = null; if (b[2] - b[0] >= 4 && b[3] - b[1] >= 4) L.blocks.push(b); return changed(); }
      if (drag) { drag = null; changed(); }
    };
    $('#tools').onclick = e => { const b = e.target.closest('button'); if (b) { S.tool = b.dataset.t; tidy(); } };
    if ($('#lev')) $('#lev').onclick = e => { const b = e.target.closest('button'); if (b && !busy) { S.levels = +b.dataset.l; tidy(); } };
    $('#middle').onchange = e => { L.middle = e.target.checked; changed(); };
    if ($('#blue')) $('#blue').onchange = e => { L.distractor = e.target.checked; changed(); };
    const fresh = (layout, start, goals) => () => { S.layout = layout; S.start = [...start]; S.goals = goals; S.dirty = true; draw(); };
    $('#plain').onclick = fresh(null, w.start, []);
    $('#maze').onclick = fourroom() ? fresh({ doors: [56, 168, 56, null], blocks: [[150, 80, 200, 88]], middle: true, distractor: true }, [60, 60, 170, 180], [[165, 50], [60, 165]]) : fresh({ doors: [80], blocks: [[50, 120, 85, 130]], middle: true, distractor: true }, [70, 70], [[150, 70], [70, 90]]);
    const lock = on => { busy = on; $$('.yard button, .yard input', v).forEach(b => { b.disabled = on; }); $('#halt').disabled = !on; };
    const attempt = async (job) => { // one long request at a time, stopped by Stop or by changing tab
      const me = view, stop = S.stop = new AbortController(); lock(true); warn();
      try { await job(stop.signal, () => { if (me !== view) { stop.abort(); return false; } return true; }); } catch (e) { if (me === view) { warn(e); if (e.name === 'AbortError') $('#news').textContent = tx('Interrotto.', 'Stopped.'); } }
      if (me === view) lock(false);
    };
    $('#halt').onclick = () => S.stop?.abort();
    $('#gauge').onclick = () => attempt(async (signal, on) => {
      $('#known').innerHTML = `<p class="note">${tx('Prova 40 mosse in questo spazio…', 'Trying 40 moves in this space…')}</p>`;
      const d = await api('familiar', request(), signal); if (!on()) return;
      const ratio = d.here.error / d.original.error, lost = d.here.error > d.here.still;
      $('#known').innerHTML = stats([['×' + num(ratio), tx('errore rispetto allo spazio originale', 'error compared with the original space')]]) + `<div class="say">${lost ? tx('<b>Non lo capisce.</b> Sbaglia più di chi risponde "non cambia nulla".', '<b>It does not understand it.</b> It is more wrong than answering "nothing changes".') : ratio < 1.5 ? tx('<b>Si sente a casa.</b> Immagina quasi come nello spazio che conosce.', '<b>It feels at home.</b> It imagines almost as in the space it knows.') : tx('<b>Se la cava.</b> Immagina peggio, ma ancora molto meglio di chi risponde "non cambia nulla".', '<b>It copes.</b> It imagines worse, but still much better than answering "nothing changes".')}</div><p class="note">${tx(`Errore qui ${num(d.here.error, 0)}, nello spazio originale ${num(d.original.error, 0)}, rispondendo "non cambia nulla" ${num(d.here.still, 0)}.`, `Error here ${num(d.here.error, 0)}, in the original space ${num(d.original.error, 0)}, answering "nothing changes" ${num(d.here.still, 0)}.`)}</p>`;
    });
    $('#run').onclick = () => attempt(async (signal, on) => {
      let frame = null, plan = null, trail = [S.start.slice(0, 2)], budget = 0, mine = S.goals; const done = [];
      $('#score').innerHTML = ''; $('#news').textContent = tx('Osserva lo spazio…', 'Looking at the space…');
      $('#yl').innerHTML = legend([['--goal', tx('obiettivi', 'goals')], ['--real', tx('percorso reale', 'real path')], ['--dream', fourroom() && S.levels === 3 ? tx('futuro immaginato: il numero è il livello', 'imagined future: the number is the level') : tx('futuri immaginati', 'imagined futures')]]);
      const show = () => drawFrame(cv, frame, () => {
        path(c, k, trail, css('--real'), [], 5, false);
        (plan || []).forEach(p => {
          const col = css('--dream'), deep = plan.length > 1, end = p.path.at(-1);
          c.globalAlpha = .2; p.others.forEach(o => path(c, k, o, col, [], 2, false)); c.globalAlpha = 1;
          path(c, k, p.path, col, [[], [], [16, 8], [5, 10]][p.level], p.level === 1 ? 7 : 4);
          if (deep) { c.fillStyle = col; c.beginPath(); c.arc(end[0] * k, end[1] * k, 15, 0, 7); c.fill(); c.fillStyle = css('--surface'); c.font = '700 20px system-ui'; c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillText(p.level, end[0] * k, end[1] * k); }
        });
        flags();
      });
      try {
        for await (const e of lines('live', { ...request({ goals: mine, levels: S.levels, seed: S.luck++ }), moves: undefined }, signal)) {
          if (!on()) return;
          if (e.goals) { S.goals = e.goals; frame = e.frame; budget = e.budget; S.dirty = true; }
          if (e.frame) frame = e.frame;
          if (e.plan) plan = e.plan; // stays visible while it acts
          if (e.trail) trail.push(...e.trail);
          if (e.plan || e.trail) $('#news').textContent = tx(`Obiettivo ${e.goal + 1} di ${S.goals.length}: ${e.steps} passi su ${budget}.`, `Goal ${e.goal + 1} of ${S.goals.length}: ${e.steps} steps out of ${budget}.`);
          if (e.end) {
            done.push([e.goal + 1, e.blocked ? tx('irraggiungibile: è chiuso dai muri', 'unreachable: walled off') : e.done ? tx('raggiunto', 'reached') : tx('non raggiunto', 'not reached'), e.blocked ? '–' : e.steps]);
            $('#score').innerHTML = table([tx('Obiettivo', 'Goal'), tx('Esito', 'Outcome'), tx('Passi', 'Steps')], done);
            plan = null;
          } else show();
        }
        const won = done.filter(x => x[1] === tx('raggiunto', 'reached')).length;
        $('#news').innerHTML = tx(`<b>${won} obiettivi raggiunti su ${done.length}.</b> Ogni avvio estrae futuri diversi: ripetendo, l'esito può cambiare.`, `<b>${won} of ${done.length} goals reached.</b> Each run draws different futures: repeating, the outcome can change.`);
      } finally { if (!mine.length && on()) S.goals = []; }
    });
    tidy(); paint();
  },
};

function drawTabs() {
  const button = k => `<button role="tab" data-s="${k}" aria-selected="${S.tab === k}">${TABS[k]}</button>`, all = Object.keys(TABS).filter(k => k === 'hierarchy' ? fourroom() : k === 'build' ? !pusht() : true);
  if (!all.includes(S.tab)) S.tab = 'architecture';
  $('#tabs').innerHTML = `<p class="gr">${tx('Il percorso', 'The path')}</p><div class="route">${all.slice(0, 4).map(button).join('')}</div><p class="gr">${tx('Studiarlo', 'Studying it')}</p>${all.slice(4).map(button).join('')}`;
}
async function draw() {
  const me = ++view, v = $('#view'); S.stop?.abort(); hideTip(); v.dataset.s = S.tab;
  if (!S.data) return;
  try { await DRAW[S.tab](v, () => me === view); if (me === view) warn(); } catch (e) { if (me === view) warn(e); }
}
$('#tabs').onclick = e => { const b = e.target.closest('button'); if (!b || !S.data) return; S.tab = b.dataset.s; drawTabs(); scrollTo(0, 0);
  $('#stage').hidden = S.tab === 'build';
  if (S.dirty && S.tab !== 'build') { S.dirty = false; view++; S.stop?.abort(); $('#view').innerHTML = `<p class="note">${tx('Osservo lo spazio che hai costruito…', 'Looking at the space you built…')}</p>`; return refresh(); }
  drawStage(); draw(); };
$('#tabs').onkeydown = e => { const d = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key]; if (!d) return; e.preventDefault(); const all = $$('#tabs button'), n = all[(all.indexOf(document.activeElement) + d + all.length) % all.length]; const k = n.dataset.s; n.click(); $(`#tabs [data-s=${k}]`).focus(); };

// ---- start ----

function getModel() { // the weights are not here yet
  $('#stage').hidden = true; S.data = null; view++;
  $('#view').innerHTML = `<h2>${tx('Serve il modello', 'The model is needed')}</h2><p>${tx('I pesi di questo modello sono pubblici, con licenza MIT. L\'app li scarica una volta da Hugging Face; immagini e calcoli restano sul tuo computer.', 'The weights of this model are public, under the MIT license. The app downloads them once from Hugging Face; pictures and computations stay on your computer.')}</p>
    <div class="get"><b>${NAMES[S.world.name]}</b><p class="note">${S.world.repo} · ${num(S.world.mb, 0)} MB</p><button class="primary" id="get">${tx('Scarica', 'Download')}</button><progress max="1" value="0" hidden></progress></div>`;
  $('#get').onclick = async () => {
    const w = S.world, bar = $('progress'); $('#get').disabled = true; bar.hidden = false; warn();
    try { for await (const e of lines('download', { world: w.name })) bar.value = e.done; w.ready = true; if (S.world === w) open(); } catch (e) { warn(e); if ($('#get')) $('#get').disabled = false; }
  };
}
function open() {
  localStorage.setItem('world', S.world.name); warn(); S.color = null; S.layout = null; S.goals = []; S.shut = {}; S.dirty = false;
  $('#card').textContent = `${fourroom() ? 'H-JEPA' : 'LeWorldModel'} · ${num(S.world.params, fourroom() ? 1 : 0)} ${tx('milioni di parametri · stato di 192 numeri', 'million parameters · state of 192 numbers')}`;
  $('#r-enc').textContent = $('#r-pred').textContent = '–'; ticket++; S.stop?.abort();
  drawTabs(); if (!S.world.ready) return getModel();
  S.data = null; view++; $('#view').innerHTML = `<p class="note">${tx('Carico il modello…', 'Loading the model…')}</p>`; $('#stage').hidden = S.tab === 'build'; example(); refresh();
}
(async () => {
  document.documentElement.lang = LANG;
  if (LANG === 'en') { $$('[data-en]').forEach(e => { e.textContent = e.dataset.en; }); $$('[data-en-label]').forEach(e => e.setAttribute('aria-label', e.dataset.enLabel)); $('#lang').lang = 'it'; }
  $('#lang').onclick = () => { localStorage.setItem('lang', LANG === 'it' ? 'en' : 'it'); location.reload(); };
  const m = location.hash.match(/^#window=(\d+)x(\d+)$/); // size of the dedicated window (server.py, open_window); in a normal tab resizeTo does nothing
  if (m) { const [w, h] = [Math.min(m[1], screen.availWidth), Math.min(m[2], screen.availHeight)]; resizeTo(w, h); moveTo(screen.availLeft + (screen.availWidth - w) / 2, screen.availTop + (screen.availHeight - h) / 2); history.replaceState(null, '', '/'); }
  try {
    const d = await api('worlds'); S.max = d.max_moves;
    $('#world').innerHTML = d.worlds.map(w => `<option value="${w.name}">${NAMES[w.name]}</option>`).join('');
    $('#world').onchange = e => { S.world = d.worlds.find(w => w.name === e.target.value); open(); };
    S.world = d.worlds.find(w => w.name === localStorage.getItem('world')) || d.worlds[0]; $('#world').value = S.world.name; open();
  } catch (e) { warn(e); }
})();
