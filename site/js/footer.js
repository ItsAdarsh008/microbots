/* The name, as square bots that assemble, scatter when the pointer comes near, and put themselves back.
   A toy with springs, not one of the simulators. Used twice: the footer, and the wordmark in the hero.

   MBFooter.mount(canvas)                      the footer: fills the canvas width, sets its own height
   MBFooter.mount(canvas, { fit, rest })       laid over an element (the hero's h1): letters fill fit's box,
                                               the canvas (styled larger than fit) is room to scatter into */

window.MBFooter = (function () {
  'use strict';

  const reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const MOVE = '#F26A1B';

  /* the letters, drawn on a grid nine cells tall */
  const G = {
    m: ['.......', '.......', '.......', 'XXX.XX.', 'X..X..X', 'X..X..X', 'X..X..X', 'X..X..X', 'X..X..X'],
    i: ['.', 'X', '.', 'X', 'X', 'X', 'X', 'X', 'X'],
    c: ['.....', '.....', '.....', '.XXXX', 'X....', 'X....', 'X....', 'X....', '.XXXX'],
    r: ['....', '....', '....', 'X.XX', 'XX..', 'X...', 'X...', 'X...', 'X...'],
    o: ['.....', '.....', '.....', '.XXX.', 'X...X', 'X...X', 'X...X', 'X...X', '.XXX.'],
    b: ['X....', 'X....', 'X....', 'XXXX.', 'X...X', 'X...X', 'X...X', 'X...X', 'XXXX.'],
    t: ['....', '.X..', '.X..', 'XXXX', '.X..', '.X..', '.X..', '.X..', '..XX'],
    s: ['.....', '.....', '.....', '.XXXX', 'X....', '.XXX.', '....X', '....X', 'XXXX.']
  };
  function cells(word) {                       /* [[col, row, letter], ...] and the word's width in cells */
    const out = []; let x = 0, n = 0;
    for (const ch of word) {
      const g = G[ch];
      for (let r = 0; r < 9; r++) for (let c = 0; c < g[r].length; c++) if (g[r][c] === 'X') out.push([x + c, r, n]);
      x += g[0].length + 2; n++;
    }
    return { cells: out, w: x - 2 };
  }

  function mount(canvas, opt) {
    opt = opt || {};
    const ctx = canvas.getContext('2d'), REST = opt.rest || '#ECEEF2', fit = opt.fit;
    /* laid over the hero (fit), the bots start in place and stay close to home: a ripple, not an explosion */
    const intro = !fit, pushR = fit ? 3.4 : 4.2, push = fit ? 3200 : 9000, leash = fit ? 1.8 : Infinity;
    let bots = [], pitch = 10, W = 0, H = 0, dpr = 1, raf = 0, last = 0, visible = false, started = false, played = false, popAt = 0;
    const ptr = { x: -1e4, y: -1e4, on: false };

    function layout() {
      const box = canvas.getBoundingClientRect();
      dpr = Math.min(2, window.devicePixelRatio || 1);
      let lines, parts, cols, rows, ox, oy;
      if (fit) {                                   /* letters fill the element underneath; the canvas around it is spare room */
        const f = fit.getBoundingClientRect();
        lines = ['microbots']; parts = lines.map(cells); cols = parts[0].w;
        pitch = f.width / cols;
        /* the first bot's left edge sits on the h1's left edge (bots are 0.8 pitch wide), in line with the claim below */
        ox = f.left - box.left + 0.4 * pitch; oy = f.top - box.top + (f.height - 9 * pitch) / 2 + 0.5 * pitch;
        rows = box.height / pitch;
      } else {
        lines = box.width < 640 ? ['micro', 'bots'] : ['microbots'];
        parts = lines.map(cells); cols = Math.max.apply(null, parts.map(p => p.w));
        pitch = box.width / (cols + 2);
        rows = lines.length * 9 + (lines.length - 1) * 2 + 5;               /* room above and below to scatter into */
        canvas.style.height = Math.round(rows * pitch) + 'px';
        ox = 1.5 * pitch; oy = 2.5 * pitch;
      }
      W = Math.round(box.width * dpr); H = Math.round(rows * pitch * dpr);
      canvas.width = W; canvas.height = H;
      const homes = [];
      parts.forEach(function (p, li) {
        p.cells.forEach(function (c) { homes.push([ox + c[0] * pitch, oy + (c[1] + li * 11) * pitch, li * 100 + c[2]]); });
      });
      bots = homes.map(function (h, i) {
        const old = bots[i];
        return {
          hx: h[0], hy: h[1], g: h[2], vx: 0, vy: 0,
          x: old && started ? old.x : Math.random() * box.width,
          y: old && started ? old.y : rows * pitch * (0.15 + 0.85 * Math.random()),
          wait: h[0] / box.width * 0.9 + Math.random() * 0.25                /* assemble left to right */
        };
      });
      if (reduced || !intro) bots.forEach(function (b) { b.x = b.hx; b.y = b.hy; b.wait = 0; });
      draw();
      if (started) popOut();                         /* the hero's opening nudge, if the layout landed after (or just reset) it */
    }

    function step(dt) {
      const k = 46, damp = 13.5, R = fit ? pitch * pushR : Math.max(70, pitch * pushR), R2 = R * R, L = leash * pitch;
      let moving = false;
      for (let i = 0; i < bots.length; i++) {
        const b = bots[i];
        if (b.wait > 0) { b.wait -= dt; moving = true; continue; }
        let ax = (b.hx - b.x) * k - b.vx * damp, ay = (b.hy - b.y) * k - b.vy * damp;
        if (ptr.on) {
          const dx = b.x - ptr.x, dy = b.y - ptr.y, d2 = dx * dx + dy * dy;
          if (d2 < R2) { const d = Math.sqrt(d2) || 1, f = (1 - d / R); ax += dx / d * f * f * push; ay += dy / d * f * f * push; }
        }
        b.vx += ax * dt; b.vy += ay * dt; b.x += b.vx * dt; b.y += b.vy * dt;
        if (L < Infinity) {                        /* on a leash: never further than L from home */
          const ox = b.x - b.hx, oy = b.y - b.hy, o = Math.hypot(ox, oy);
          if (o > L) { b.x = b.hx + ox / o * L; b.y = b.hy + oy / o * L; b.vx *= 0.5; b.vy *= 0.5; }
        }
        if (b.hot && Math.abs(b.hx - b.x) + Math.abs(b.hy - b.y) < 0.12 * pitch && Math.abs(b.vx) + Math.abs(b.vy) < 20) b.hot = false;   /* landed */
        if (Math.abs(b.vx) + Math.abs(b.vy) > 6 || Math.abs(b.hx - b.x) + Math.abs(b.hy - b.y) > 0.6) moving = true;
      }
      return moving;
    }
    function draw() {
      const s = pitch * 0.8 * dpr, lim = pitch * 0.45;
      ctx.clearRect(0, 0, W, H);
      for (let pass = 0; pass < 2; pass++) {
        ctx.fillStyle = pass ? MOVE : REST;
        for (let i = 0; i < bots.length; i++) {
          const b = bots[i], away = b.hot || Math.abs(b.hx - b.x) + Math.abs(b.hy - b.y) > lim || Math.abs(b.vx) + Math.abs(b.vy) > 60;
          if (away !== !!pass) continue;
          ctx.fillRect(Math.round(b.x * dpr - s / 2), Math.round(b.y * dpr - s / 2), Math.round(s), Math.round(s));
        }
      }
    }
    function frame(now) {
      raf = 0;
      const dt = Math.min(0.033, (now - last) / 1000 || 0.016); last = now;
      const moving = step(dt);
      draw();
      if (visible && (moving || ptr.on)) raf = requestAnimationFrame(frame);
    }
    /* hero only, once: the first time the canvas is on screen, each letter starts as a small circular burst: every bot
       pushed out from its letter's middle, along its own direction, by a slightly different amount. All of them orange
       until they land; after a beat they spring home and the word closes up exactly */
    const BURST = 0.9, JITTER = 0.5, HOLD = 0.22;    /* push in cells, +/- spread of that push, pause before closing */
    function popOut() {
      if (!fit || reduced || !bots.length) return;
      if (played && performance.now() - popAt > 400) return;   /* a re-layout in the opening moment replays it; later ones don't */
      if (!played) { played = true; popAt = performance.now(); }
      const box = {};
      bots.forEach(function (b) {
        const s = box[b.g] || (box[b.g] = [Infinity, -Infinity, Infinity, -Infinity]);
        s[0] = Math.min(s[0], b.hx); s[1] = Math.max(s[1], b.hx); s[2] = Math.min(s[2], b.hy); s[3] = Math.max(s[3], b.hy);
      });
      bots.forEach(function (b) {
        const s = box[b.g], cx = (s[0] + s[1]) / 2, cy = (s[2] + s[3]) / 2;
        let dx = b.hx - cx, dy = b.hy - cy, d = Math.hypot(dx, dy);
        if (d < 1e-3) { const a = Math.random() * 6.2832; dx = Math.cos(a); dy = Math.sin(a); d = 1; }   /* the exact middle: any direction */
        const r = BURST * pitch * (1 - JITTER / 2 + JITTER * Math.random());
        b.x = b.hx + dx / d * r; b.y = b.hy + dy / d * r;
        b.vx = 0; b.vy = 0; b.wait = HOLD; b.hot = true;
      });
      draw();
    }
    function kick() { if (!raf && !reduced) { last = performance.now(); raf = requestAnimationFrame(frame); } }

    function at(e) { const r = canvas.getBoundingClientRect(); ptr.x = e.clientX - r.left; ptr.y = e.clientY - r.top; ptr.on = true; kick(); }
    canvas.addEventListener('pointermove', at);
    canvas.addEventListener('pointerdown', at);
    canvas.addEventListener('pointerleave', function () { ptr.on = false; kick(); });
    canvas.addEventListener('pointerup', function (e) { if (e.pointerType !== 'mouse') { ptr.on = false; kick(); } });

    if ('ResizeObserver' in window) { let w = 0; new ResizeObserver(function () { const n = canvas.clientWidth; if (n !== w) { w = n; layout(); kick(); } }).observe(canvas); }
    else layout();
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (es) {
        visible = es[0].isIntersecting;
        if (visible) { started = true; popOut(); kick(); }
      }, { threshold: 0.25 }).observe(canvas);
    } else { visible = true; started = true; popOut(); kick(); }
  }

  return { mount: mount };
})();
