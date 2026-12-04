/* Runs inside demos/sandbox/index.html, and only when the URL has ?embed.

   It turns the linking sandbox into a bare 3D stage for the site: hides the side panel, restyles the
   scene (colours, soft shadows, slow orbit), lets the page drive it with postMessage and reports its
   numbers back. The simulation itself is not changed: every command below presses one of the
   sandbox's own controls.

   Page -> sandbox   { mb: 'cmd', cmd: 'shape' | 'text' | 'cut' | 'brain' | 'look' | 'restart' | 'sleep' | 'wake', value }
   sandbox -> page   { mb: 'sandbox', state: 'ready' | 'tick' | 'failed', title, text, step, bots, fill, attached, shape }
                     { mb: 'sandbox', state: 'wheel', dy }  and  { mb: 'sandbox', state: 'touched' } */

(function () {
  'use strict';
  var Q = new URLSearchParams(location.search);
  if (!Q.has('embed')) return;

  var say = function (o) { o.mb = 'sandbox'; try { parent.postMessage(o, '*'); } catch (e) { /* no parent */ } };
  if (typeof THREE === 'undefined' || typeof scene === 'undefined') { say({ state: 'failed' }); return; }

  var $ = function (id) { return document.getElementById(id); };
  var root = document.documentElement;
  var reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
  var coarse = matchMedia('(pointer: coarse)').matches;

  /* ---------- look: the site's palette, a bare stage ---------- */
  var PAL = {
    '--stage': Q.get('bg') || '#F3F4F6', '--bg': Q.get('bg') || '#F3F4F6',
    '--locked': '#16181D', '--free': '#AEB5C0', '--pivot': '#F26A1B', '--link': '#8D939C',
    '--cut': '#F26A1B', '--support': '#3A6FD8', '--broken': '#D4A20A', '--line': '#E1E4EA'
  };
  Object.keys(PAL).forEach(function (k) { root.style.setProperty(k, PAL[k]); });
  root.style.colorScheme = 'light';

  var st = document.createElement('style');
  st.textContent =
    'html, body { background: var(--stage) !important; overflow: hidden; }' +
    '.app { grid-template-columns: minmax(0, 1fr) !important; grid-template-rows: minmax(0, 1fr) !important; height: 100% !important; }' +
    '.panel, .look, .status, .hint { display: none !important; }' +
    '.stage canvas { cursor: grab; touch-action: pan-y; }' +
    '.stage canvas:active { cursor: grabbing; }';
  document.head.appendChild(st);

  /* soft shadows on an invisible floor, and a little more light so dark bots keep their faces */
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  sun.castShadow = true;
  sun.intensity = 1.0;
  sun.position.set(-14, -20, 34);
  sun.shadow.mapSize.set(1024, 1024);
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5)); resize();   /* it shares the page's main thread: keep each frame cheap */
  sun.shadow.radius = 5;
  sun.shadow.bias = -0.0006;
  sun.shadow.normalBias = 0.03;
  var sc = sun.shadow.camera;
  sc.left = -38; sc.right = 38; sc.top = 30; sc.bottom = -30; sc.near = 1; sc.far = 120; sc.updateProjectionMatrix();
  scene.children.forEach(function (o) { if (o.isHemisphereLight) { o.intensity = 0.95; o.groundColor.set('#B8BDC6'); } });
  cubes.material = new THREE.MeshStandardMaterial({ roughness: 0.45, metalness: 0 });   /* black bots need a highlight to read as cubes */
  var floor = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), new THREE.ShadowMaterial({ opacity: 0.22 }));
  floor.position.z = -0.5; floor.receiveShadow = true; world.add(floor);
  cubes.castShadow = true; cubes.receiveShadow = true;
  if (typeof BOT !== 'undefined') BOT.group.traverse(function (o) { if (o.isMesh) { o.castShadow = true; } });
  ghost.material.size = 0.2; ghost.material.opacity = 0.4;
  readColours();

  /* the page scrolls past this stage, so the wheel and vertical swipes must not be captured */
  controls.enableZoom = false; controls.enablePan = false;
  if (coarse) controls.enableRotate = false;
  controls.autoRotate = !reducedMotion; controls.autoRotateSpeed = 0.45;
  var idle = 0;
  renderer.domElement.addEventListener('pointerdown', function () { controls.autoRotate = false; manual(); clearTimeout(idle); say({ state: 'touched' }); });
  window.addEventListener('wheel', function (e) {       /* this page can't scroll: hand the wheel to the one that can */
    if (e.ctrlKey) return;
    e.preventDefault();
    say({ state: 'wheel', dy: e.deltaY * (e.deltaMode === 1 ? 40 : e.deltaMode === 2 ? window.innerHeight : 1) });
  }, { passive: false });
  renderer.domElement.addEventListener('pointerup', function () {
    clearTimeout(idle); if (!reducedMotion) idle = setTimeout(function () { controls.autoRotate = true; }, 6000);
  });

  /* camera: frame the build, leaving room for the page's text over the lower left */
  var OFF = Q.get('off') !== '0';
  function frameShot() {
    var w = stage.clientWidth, h = Math.max(1, stage.clientHeight), wide = w / h;
    var d = wide > 1.5 ? 1 : wide > 1 ? 1.25 : 1.9;
    controls.target.set(0, 0, botLook && MODEL === 'faces' ? 12 : 4.5);
    camera.position.set(14 * d, -46 * d, 30 * d);
    if (OFF && wide > 1.3) camera.setViewOffset(w * 1.22, h * 1.1, 0, h * 0.1, w, h); else camera.clearViewOffset();
    controls.update();
  }

  /* ---------- sleep while off screen ---------- */
  var raf = window.requestAnimationFrame.bind(window), asleep = false, held = null;
  var prev = 0, ema = 16, seen = 0, quality = 2;
  function watch(now) {                                 /* if the device can't keep up: drop shadows, then resolution */
    if (prev) { var d = Math.min(250, now - prev); ema += (d - ema) * 0.08; seen++; }
    prev = now;
    if (seen > 50 && ema > 30 && quality > 0) {
      quality--; seen = 0;
      if (quality === 1) { sun.castShadow = false; renderer.shadowMap.enabled = false; floor.visible = false; cubes.material.needsUpdate = true; }
      else { renderer.setPixelRatio(1); resize(); }
    }
  }
  window.requestAnimationFrame = function (cb) {
    if (asleep) { held = cb; return 0; }
    return raf(function (t) { watch(t); cb(t); });
  };
  function sleep() { asleep = true; }
  function wake() { if (!asleep) return; asleep = false; prev = 0; if (held) { var cb = held; held = null; raf(cb); } }

  /* ---------- bigger words: two lines, and a pile that grows with the word ----------
     The sandbox draws "Type something" on one line, 34 bots wide. Past about 5 letters the letters are scaled down
     to fit, hit the 5-bot minimum height and run off both ends of the canvas, so a long word came out clipped and
     mushy (MICROBOTS, SWARMROBOT). This swaps in the same drawing with a second line when that makes the letters
     taller, and sizes the spares to the word. Everything after the target is the sandbox's own code. */
  var WORD_SPARE_MIN = 90, WORD_SPARE_FRAC = 0.25, WORD_BOTS_MAX = 1400;     /* spares: 25% of the word, at least 90; word + spares <= 1,400 bots */
  if (typeof SHAPES !== 'undefined' && SHAPES.text && typeof FACES !== 'undefined') {
    SHAPES.text.make = function (t) {
      var raw = (($('text').value || '').toUpperCase().replace(/\s+/g, ' ').trim()) || '123';
      var PX = 12, W = 34, X0 = 15, Y0 = 14, DEPTH = 3, FONT = '"Arial Black", "Arial Bold", Arial, sans-serif';
      var c = document.createElement('canvas'), g = c.getContext('2d', { willReadFrequently: true });
      g.font = '900 100px ' + FONT;
      var capRatio = (g.measureText('H').actualBoundingBoxAscent || 72) / 100;
      function fit(lines) {                              /* tallest cap height (in bots) at which every line fits the width */
        var hh = lines.length > 1 ? 9 : 15;              /* two lines of 9 + the 20-bot ceiling; one line of 15 as before */
        for (; hh >= 3; hh--) {
          g.font = '900 ' + (hh * PX / capRatio) + 'px ' + FONT;
          var wide = 0; lines.forEach(function (s) { wide = Math.max(wide, g.measureText(s).width); });
          if (wide <= W * PX) break;
        }
        return hh;
      }
      var lines = [raw], h = fit(lines);
      if (raw.length > 3) {                              /* try splitting at the space nearest the middle, else the middle of the word */
        var mid = raw.length / 2, cut = -1;
        for (var k = 1; k < raw.length - 1; k++) if (raw[k] === ' ' && (cut < 0 || Math.abs(k - mid) < Math.abs(cut - mid))) cut = k;
        var two = cut > 0 ? [raw.slice(0, cut), raw.slice(cut + 1)] : [raw.slice(0, Math.ceil(mid)), raw.slice(Math.ceil(mid))];
        var h2 = fit(two);
        if (h2 >= h + 2) { lines = two; h = h2; }
      }
      var rows = h * lines.length;
      g.font = '900 ' + (h * PX / capRatio) + 'px ' + FONT; g.fillStyle = '#000'; g.textBaseline = 'alphabetic';
      c.width = W * PX; c.height = rows * PX;
      g.font = '900 ' + (h * PX / capRatio) + 'px ' + FONT; g.fillStyle = '#000'; g.textBaseline = 'alphabetic';
      lines.forEach(function (s, li) { g.fillText(s, (W * PX - g.measureText(s).width) / 2, (li + 1) * h * PX); });
      var px = g.getImageData(0, 0, c.width, c.height).data;
      for (var cx = 0; cx < W; cx++) for (var r = 0; r < rows; r++) {
        var sx = Math.floor((cx + 0.5) * PX), sy = Math.floor((r + 0.5) * PX);
        if (px[(sy * c.width + sx) * 4 + 3] < 110) continue;
        for (var d = 0; d < DEPTH; d++) t[idx(X0 + cx, Y0 + d, rows - 1 - r)] = 1;
      }
      var linked = new Uint8Array(N), q = [];             /* parts that wouldn't touch the floor get a support column, as in the sandbox */
      for (var i = 0; i < LAYER; i++) if (t[i]) { linked[i] = 1; q.push(i); }
      for (var m = 0; m < q.length; m++) {
        var ii = q[m], x = xOf(ii), y = yOf(ii), z = zOf(ii);
        for (var f = 0; f < FACES.length; f++) { var a = x + FACES[f][0], b = y + FACES[f][1], e = z + FACES[f][2]; if (inG(a, b, e)) { var j = idx(a, b, e); if (t[j] && !linked[j]) { linked[j] = 1; q.push(j); } } }
      }
      var extra = new Uint8Array(N), cells = 0;
      for (var n = 0; n < N; n++) if (t[n] && !linked[n] && (zOf(n) === 0 || !t[n - LAYER])) {
        for (var u = n - LAYER; u >= 0 && !t[u]; u -= LAYER) extra[u] = 1;
      }
      for (var p = 0; p < N; p++) if (t[p] || extra[p]) cells++;
      SHAPES.text.spares = Math.max(0, Math.min(Math.max(WORD_SPARE_MIN, Math.ceil(cells * WORD_SPARE_FRAC)), WORD_BOTS_MAX - cells));
      SHAPES.text.text = '"' + lines.join(' / ') + '", ' + h + ' bots tall' + (lines.length > 1 ? ' a line' : '') + '.';
      SHAPES.text.cut = [X0 + 11, X0 + 23, 0, NY, Math.floor(rows / 2), NZ];
      return extra;
    };
  }

  /* ---------- the director: build, cut, repair, next shape, until someone takes over ---------- */
  var LIST = (Q.get('list') || 'arch,dome,bridge,spiral').split(',');
  var at = 0, auto = true, phase = 'build', wait = 0, lastStep = -1;
  function manual() { auto = false; }
  function pick(shape, word) {
    if (word !== undefined) $('text').value = word;
    $('shape').value = shape; pickShape();
    phase = 'build'; wait = 0; frameShot();
  }
  function filledNow() { return $('sFill').textContent === '100%'; }
  function direct() {
    if (!auto || asleep) return;
    var step = +$('sStep').textContent || 0;
    if (step === lastStep) return;                       /* paused, or between ticks */
    lastStep = step;
    var stuck = typeof S !== 'undefined' && S.stalls > 90;
    if (phase === 'build' && (filledNow() || stuck)) { phase = 'hold'; wait = step + 26; }
    else if (phase === 'hold' && step >= wait) { $('cut').click(); phase = 'repair'; }
    else if (phase === 'repair' && (filledNow() || stuck) ) { phase = 'rest'; wait = step + 60; }
    else if (phase === 'rest' && step >= wait) { at = (at + 1) % LIST.length; pick(LIST[at]); }
  }

  /* ---------- commands from the page ---------- */
  window.addEventListener('message', function (e) {
    var m = e.data; if (!m || m.mb !== 'cmd') return;
    if (m.cmd === 'sleep') return sleep();
    if (m.cmd === 'wake') return wake();
    manual();
    if (m.cmd === 'shape') pick(m.value);
    else if (m.cmd === 'text') pick('text', String(m.value || '').slice(0, 10));
    else if (m.cmd === 'cut') $('cut').click();
    else if (m.cmd === 'restart') $('reset').click();
    else if (m.cmd === 'brain') $(m.value === 'model' ? 'brainModel' : 'brainRules').click();
    else if (m.cmd === 'look') { $(m.value === 'bot' ? 'lookBot' : 'lookCube').click(); frameShot(); }
    report();
  });

  /* ---------- numbers back to the page ---------- */
  function report(state) {
    say({
      state: state || 'tick', title: $('statusTitle').textContent, text: $('statusText').textContent,
      step: +$('sStep').textContent || 0, bots: +$('sBots').textContent || 0,
      fill: $('sFill').textContent, attached: $('sConn').textContent, shape: $('shape').value,
      brain: $('brainModel').getAttribute('aria-pressed') === 'true' ? 'model' : 'rules', look: botLook ? 'bot' : 'cube',
      fps: Math.round(1000 / ema), frames: seen, quality: quality
    });
  }
  setInterval(function () { direct(); if (!asleep) report(); }, 250);

  /* ---------- start: cubes, the first shape, already under way ---------- */
  setLook(false);
  speed = +(Q.get('speed') || 16);
  pick(LIST[0]);
  /* skip the first empty seconds. In slices of a few ms, not one long block: this frame shares the page's thread */
  var head = reducedMotion ? 0 : +(Q.get('head') || 45), wasPlaying = playing;
  playing = false;
  (function ahead() {
    if (asleep) return setTimeout(ahead, 250);                      /* off screen: carry on later */
    var t = performance.now();
    while (head > 0 && performance.now() - t < 6) { tick(); head--; }
    if (head > 0) return setTimeout(ahead, 0);
    updateGhost(); linkCount = updateLinks(); setStats(); draw(1);
    playing = wasPlaying;
    if (reducedMotion) $('play').click();                           /* start paused; the page offers a Play button */
    report('ready');
  })();
  new ResizeObserver(frameShot).observe(stage);
})();
