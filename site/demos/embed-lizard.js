/* Runs inside demos/lizard/index.html, and only when the URL has ?embed.

   It strips the demo down to its canvas so the site can show the live particle swarm on its own,
   lets the page press the demo's buttons with postMessage, and reports its numbers back.
   The simulation is not changed.

   Page -> demo   { mb: 'cmd', cmd: 'wipe' | 'cut-tail' | 'rip-foot' | 'reset' | 'sleep' | 'wake' }
   demo -> page   { mb: 'lizard', state: 'ready' | 'tick' | 'failed', step, particles, match }
                  { mb: 'lizard', state: 'wheel', dy } */

(function () {
  'use strict';
  var Q = new URLSearchParams(location.search);
  if (!Q.has('embed')) return;

  var say = function (o) { o.mb = 'lizard'; try { parent.postMessage(o, '*'); } catch (e) { /* no parent */ } };
  var $ = function (id) { return document.getElementById(id); };
  if (!window.NPA_MODELS || !Object.keys(window.NPA_MODELS).length || !$('view')) { say({ state: 'failed' }); return; }

  var st = document.createElement('style');
  st.textContent =
    'html, body { background: #0d0f15 !important; margin: 0; overflow: hidden; height: 100%; }' +
    'main { max-width: none !important; padding: 0 !important; height: 100%; }' +
    'main > h1, main > p.sub, main > footer, #empty, .panel, .hint { display: none !important; }' +
    '.layout { display: block !important; height: 100%; }' +
    '.stage { border: 0 !important; border-radius: 0 !important; background: #0d0f15 !important; height: 100%; display: grid; place-items: center; }' +
    'canvas { width: min(100vw, 100vh) !important; height: auto !important; touch-action: ' + (matchMedia('(pointer: coarse)').matches ? 'pan-y' : 'none') + '; }';
  document.head.appendChild(st);
  document.documentElement.style.colorScheme = 'dark';

  /* sleep while off screen */
  var raf = window.requestAnimationFrame.bind(window), asleep = false, held = null;
  window.requestAnimationFrame = function (cb) { if (asleep) { held = cb; return 0; } return raf(cb); };
  function wake() { if (!asleep) return; asleep = false; if (held) { var cb = held; held = null; raf(cb); } }

  /* when nobody is touching it, show what it does: damage, heal, regrow from a single seed */
  var SHOW = ['wipe', 'rip-foot', 'wipe', 'reset'], at = 0, touched = 0, timer = 0;
  var reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  function show() {
    clearTimeout(timer);
    timer = setTimeout(function () {
      if (!asleep && Date.now() - touched > 20000) { $(SHOW[at]).click(); at = (at + 1) % SHOW.length; }
      show();
    }, 7000);
  }
  if (!reduced) show();
  $('view').addEventListener('pointerdown', function () { touched = Date.now(); });
  window.addEventListener('wheel', function (e) {       /* this page can't scroll: hand the wheel to the one that can */
    if (e.ctrlKey) return;
    e.preventDefault();
    say({ state: 'wheel', dy: e.deltaY * (e.deltaMode === 1 ? 40 : e.deltaMode === 2 ? window.innerHeight : 1) });
  }, { passive: false });

  window.addEventListener('message', function (e) {
    var m = e.data; if (!m || m.mb !== 'cmd') return;
    if (m.cmd === 'sleep') { asleep = true; return; }
    if (m.cmd === 'wake') return wake();
    if (['wipe', 'cut-tail', 'rip-foot', 'reset'].indexOf(m.cmd) >= 0) { touched = Date.now(); $(m.cmd).click(); }
  });

  function report(state) {
    say({ state: state || 'tick', step: $('s-step').textContent, particles: $('s-n').textContent, match: $('s-iou').textContent });
  }
  setInterval(function () { if (!asleep) report(); }, 300);
  report('ready');
})();
