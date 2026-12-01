/* The lizard's simulation, off the main thread.

   One step of the swarm takes ~20 ms. On the page's thread that ate every frame, so the page
   (and anything embedding it) stuttered. Here it runs in a worker: the page only draws.

   page -> worker  { cmd: 'load', name, n } | { cmd: 'reseed' } | { cmd: 'pause', on } | { cmd: 'speed', value }
                   { cmd: 'erase' | 'remove', x, y, r } | { cmd: 'drag', x, y, r, dx, dy }
                   { cmd: 'damage', what: 'head' | 'tail' | 'foot' }
                   { cmd: 'ack' }   the last frame was drawn: send the next one
   worker -> page  { n, n0, steps, rate, x: Float32Array(2n), rgb: Uint8Array(3n) }

   Frames go out one at a time and the next only after an 'ack', so when the page stops drawing
   (asleep off screen, a background tab) the worker stops stepping too. */

self.window = self;                      /* the weight files register on window.NPA_MODELS */
importScripts('npa.js');
['weights/lizard_paper.js', 'weights/ours.js'].forEach(function (f) { try { importScripts(f); } catch (e) { /* a missing file is fine */ } });

const models = self.NPA_MODELS || {};
let swarm = null, paused = false, speed = 40, owed = 0, last = performance.now();
let waiting = false, dirty = true, rateSteps = 0, rateT = last, rate = 0;

function send() {
  const n = swarm.n, x = swarm.x.slice(0, 2 * n), rgb = new Uint8Array(3 * n), c = [0, 0, 0];
  for (let i = 0; i < n; i++) { NPA.colour(swarm.s, i, c); rgb[3 * i] = c[0]; rgb[3 * i + 1] = c[1]; rgb[3 * i + 2] = c[2]; }
  postMessage({ n: n, n0: swarm.n0, steps: swarm.steps, rate: rate, x: x, rgb: rgb }, [x.buffer, rgb.buffer]);
  waiting = true; dirty = false;
}

let sentAt = 0;
function loop() {
  const now = performance.now(), dt = Math.min(now - last, 100); last = now;
  const asleep = waiting && now - sentAt > 300;            /* the page has stopped drawing: stop stepping too */
  if (swarm && !paused && !asleep) {
    owed = Math.min(owed + dt / 1000 * speed, 4);         /* too slow for the requested speed: do not pile up */
    if (owed >= 1) { swarm.step(); owed--; rateSteps++; dirty = true; }
  }
  if (now - rateT > 1000) { rate = Math.round(rateSteps * 1000 / (now - rateT)); rateSteps = 0; rateT = now; }
  if (swarm && dirty && !waiting) { send(); sentAt = now; }
  setTimeout(loop, swarm && !paused && !asleep && owed >= 1 ? 0 : 4);
}

onmessage = function (e) {
  const m = e.data;
  if (m.cmd === 'ack') { waiting = false; return; }
  if (m.cmd === 'load') { const md = models[m.name]; swarm = new NPA.Swarm(md, m.n, { eps: md.eps }); owed = 0; }
  if (!swarm) return;
  if (m.cmd === 'reseed') swarm.reseed();
  else if (m.cmd === 'pause') paused = !!m.on;
  else if (m.cmd === 'speed') speed = +m.value;
  else if (m.cmd === 'erase') swarm.erase(m.x, m.y, m.r);
  else if (m.cmd === 'remove') swarm.remove(m.x, m.y, m.r);
  else if (m.cmd === 'drag') swarm.drag(m.x, m.y, m.r, m.dx, m.dy);
  else if (m.cmd === 'damage') {
    if (m.what === 'head') { const p = swarm.landmark('head'); swarm.erase(p[0], p[1], 0.3); }
    else if (m.what === 'tail') { const p = swarm.landmark('tail'); swarm.remove(p[0], p[1], 0.25); }
    else if (m.what === 'foot') { const p = swarm.landmark('left'); swarm.drag(p[0], p[1], 0.2, -0.3, 0); }
  }
  dirty = true;
};

loop();
