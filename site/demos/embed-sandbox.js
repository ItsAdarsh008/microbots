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
