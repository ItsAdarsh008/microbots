/* Plays back recorded runs of the learned 2D swarm (data/swarm-*.js) on a canvas.

   The data is real model output: bot positions for every frame of a run, exported by
   pitch/build_data.py on the pitch-3d branch. Nothing here simulates anything. It only
   interpolates between recorded frames and draws dots.

   MBSwarm.mount(canvas, mode, options) -> player
     mode     'hero'   256 bots forming shape after shape (the picked runs in data/swarm-top.js)
              'repair' form, cut a chunk, refill
              'wall'   24 shapes the model never trained on
              'pucks'  40 flat bots forming three shapes
     options  { dot, ghost, accent, lid, onShape(name, n) }
              hero only: floor (draw as bots with a shadow, movers in the accent colour), cx, cy (0..1), scale
   player.setPaused(bool), player.paused */

window.MBSwarm = (function () {
  'use strict';

  const TAU = Math.PI * 2;
  const clamp = (x, a, b) => Math.min(b === undefined ? 1 : b, Math.max(a === undefined ? 0 : a, x));
  const ease = u => (u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2);
  const easeOut = u => 1 - Math.pow(1 - u, 3);
  const reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ---- data loading: two files, each fetched once and only when a player that needs it comes near the screen ---- */
  const FILE = { hero: 'top', pucks: 'pucks', repair: 'more', wall: 'more' };
  const files = {};
  function load(mode, cb) {
    const name = FILE[mode], f = files[name] || (files[name] = { state: 'idle', waiting: [] });
    if (f.state === 'ready') return cb(window.DATA.swarm);
    f.waiting.push(cb);
    if (f.state !== 'idle') return;
    f.state = 'loading';
    const s = document.createElement('script');
    s.src = 'data/swarm-' + name + '.js';
    s.onload = function () { f.state = 'ready'; f.waiting.splice(0).forEach(g => g(window.DATA.swarm)); };
    s.onerror = function () { f.state = 'failed'; };
    document.head.appendChild(s);
  }

  /* ---- decoding ---- */
  function b64(s, T) {
    const bin = atob(s), u = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
    return new T(u.buffer);
  }
  function seq(sq) {
    if (!sq.a) { sq.a = b64(sq.xy, Int16Array); sq.buf = new Float32Array(sq.n * 2); }
    return sq;
  }
  /* positions at fraction u of a run, linearly interpolated between recorded frames */
  function seqAt(sq, u, q) {
    seq(sq);
    const f = clamp(u) * (sq.f - 1), i = Math.min(sq.f - 2, Math.floor(f)), a = f - i;
    const n2 = sq.n * 2, A = sq.a, o = sq.buf, k = 1 / q;
    for (let j = 0; j < n2; j++) { const p0 = A[i * n2 + j]; o[j] = (p0 + (A[(i + 1) * n2 + j] - p0) * a) * k; }
    return o;
  }
  /* the target shape as a soft 64 x 64 silhouette */
  function ghost(sq, color) {
    const key = 'g' + color;
    if (!sq[key]) {
      const c = document.createElement('canvas'); c.width = c.height = 64;
      const x = c.getContext('2d'); x.fillStyle = color;
      for (let r = 0; r < 64; r++) for (let q = 0; q < 64; q++) if (sq.occ.charCodeAt(r * 64 + q) === 49) x.fillRect(q, 63 - r, 1, 1);
      sq[key] = c;
    }
    return sq[key];
  }
  /* form, hold, un-form: the fraction of the run to show at time t, and which cycle we're in */
  function cycle(t, form, hold, back, rest) {
    const per = form + hold + back + rest, k = Math.floor(t / per), x = t - k * per;
    const u = x < form ? ease(x / form) : x < form + hold ? 1 : x < form + hold + back ? 1 - ease((x - form - hold) / back) : 0;
    return [k, u];
  }

  function Player(canvas, mode, opt) {
    this.c = canvas; this.ctx = canvas.getContext('2d'); this.mode = mode;
    this.o = Object.assign({ dot: '#F6F7FA', ghost: '#17181C', accent: '#F39C34', lid: '#E6E8EC' }, opt || {});
    this.t = 0; this.last = 0; this.paused = false; this.visible = false; this.D = null; this.raf = 0; this.shape = '';
    const self = this;
    this.frame = function (now) {
      self.raf = 0;
      if (!self.D) return;
      const dt = Math.min(0.1, (now - self.last) / 1000 || 0); self.last = now;
      self.dt = self.paused || reduced ? 0 : dt;
      if (!self.paused && !reduced) self.t += dt;
      self.draw();
      if (self.visible && !self.paused && !reduced) self.raf = requestAnimationFrame(self.frame);
    };
    if ('ResizeObserver' in window) new ResizeObserver(function () { self.size(); self.kick(); }).observe(canvas);
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (es) {
        self.visible = es[0].isIntersecting;
        if (self.visible) { if (!self.D) load(mode, function (D) { self.D = D; self.size(); self.kick(); }); else self.kick(); }
      }, { rootMargin: '200px' }).observe(canvas);
    } else { this.visible = true; load(mode, function (D) { self.D = D; self.size(); self.kick(); }); }
  }

  Player.prototype.size = function () {
    const r = this.c.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
    if (this.c.width !== w || this.c.height !== h) { this.c.width = w; this.c.height = h; }
    this.W = w; this.H = h;
  };
  Player.prototype.kick = function () {
    if (this.raf || !this.D) return;
    this.last = performance.now();
    this.raf = requestAnimationFrame(this.frame);
  };
  Player.prototype.setPaused = function (p) { this.paused = p; if (!p) this.kick(); };

  Player.prototype.dots = function (pts, n, cx, cy, s, r, color, keep, want, dx, dy) {
    const ctx = this.ctx; ctx.fillStyle = color; ctx.beginPath();
    cx += dx || 0; cy += dy || 0;
    for (let i = 0; i < n; i++) {
      if (keep && !!keep[i] !== want) continue;
      const x = cx + pts[2 * i] * s, y = cy - pts[2 * i + 1] * s;
      ctx.moveTo(x + r, y); ctx.arc(x, y, r, 0, TAU);
    }
    ctx.fill();
  };
  Player.prototype.ghost = function (sq, cx, cy, s, alpha) {
    const ctx = this.ctx; ctx.save(); ctx.globalAlpha = alpha === undefined ? 1 : alpha;
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(ghost(sq, this.o.ghost), cx - s, cy - s, 2 * s, 2 * s); ctx.restore();
  };
  Player.prototype.say = function (sq) {
    if (sq.shape !== this.shape) { this.shape = sq.shape; if (this.o.onShape) this.o.onShape(sq.shape, sq.n); }
  };

  /* the wall: 24 shapes, each forming, holding, letting go and resting on its own clock. 6,144 dots, so only the
     shapes whose bots moved since the last frame are redrawn; the ones holding still are left as they are */
  Player.prototype.drawWall = function (t) {
    const ctx = this.ctx, W = this.W, H = this.H, D = this.D, q = D.q, Wl = D.wall, cols = W >= H ? 6 : 4, rows = Math.ceil(Wl.length / cols);
    const cell = Math.min(W / cols, H / rows), x0 = (W - cell * cols) / 2, y0 = (H - cell * rows) / 2;
    const key = W + 'x' + H;
    if (this.wallKey !== key || !this.wallU) { this.wallKey = key; this.wallU = new Float64Array(Wl.length).fill(-1); ctx.clearRect(0, 0, W, H); }
    for (let i = 0; i < Wl.length; i++) {
      const sq = Wl[i], cc = i % cols, rr = Math.floor(i / cols);
      const u = reduced ? 1 : cycle(Math.max(0, t - 0.1 - 0.07 * (cc + rr)), 2.4, 4.5, 1.0, 0.3)[1];
      if (u === this.wallU[i]) continue;
      this.wallU[i] = u;
      const px = x0 + (cc + 0.5) * cell, py = y0 + (rr + 0.5) * cell, sc = cell * 0.5;
      ctx.save(); ctx.beginPath(); ctx.rect(px - sc, py - sc, cell, cell); ctx.clip();
      ctx.clearRect(px - sc, py - sc, cell, cell);
      this.ghost(sq, px, py, sc, 1);
      this.dots(seqAt(sq, u, q), sq.n, px, py, sc, Math.max(0.6, 0.33 * sq.sp * sc), this.o.dot);
      ctx.restore();
    }
  };

  Player.prototype.draw = function () {
    const ctx = this.ctx, W = this.W, H = this.H, D = this.D, q = D.q, t = reduced ? 1e9 : this.t;
    if (this.mode === 'wall') return this.drawWall(t);
    ctx.clearRect(0, 0, W, H);
    const m = Math.min(W, H);

    if (this.mode === 'hero') {
      const S = D.top, c = reduced ? [0, 1] : cycle(Math.max(0, t - 0.4), 2.2, 1.6, 1.1, 0.3), sq = S[c[0] % S.length];
      const o = this.o, s = m * (o.scale || 0.56), cx = W * (o.cx || 0.5), cy = H * (o.cy || 0.5); this.say(sq);
      const P = seqAt(sq, c[1], q), r = 0.33 * sq.sp * s;
      if (!o.floor) { this.dots(P, sq.n, cx, cy, s, r, o.dot); return; }
      /* bots on a floor: a soft shadow under each, and anything still moving drawn in the accent colour */
      if (!this.prev || this.prev.length !== P.length) { this.prev = new Float32Array(P.length); this.prev.set(P); }
      if (!this.mv || this.mv.length !== sq.n) this.mv = new Uint8Array(sq.n);
      const lim = 0.085 * (this.dt || 0), lim2 = lim * lim;
      if (this.dt) for (let i = 0; i < sq.n; i++) {
        const dx = P[2 * i] - this.prev[2 * i], dy = P[2 * i + 1] - this.prev[2 * i + 1];
        this.mv[i] = dx * dx + dy * dy > lim2 ? 1 : 0;
      }
      this.prev.set(P);
      this.dots(P, sq.n, cx, cy, s, r * 1.04, 'rgba(15,18,28,0.15)', null, false, r * 0.25, r * 0.45);
      this.dots(P, sq.n, cx, cy, s, r, o.dot, this.mv, false);
      this.dots(P, sq.n, cx, cy, s, r, o.accent, this.mv, true);
      return;
    }

    if (this.mode === 'pucks') {
      const S = D.pucks, c = reduced ? [0, 1] : cycle(Math.max(0, t - 0.3), 2.6, 2.0, 1.2, 0.3), sq = S[c[0] % S.length];
      const s = m * 0.6, P = seqAt(sq, c[1], q), r = 0.36 * sq.sp * s, cx = W / 2, cy = H / 2; this.say(sq);
      this.ghost(sq, cx, cy, s, 1);
      this.dots(P, sq.n, cx, cy, s, r, this.o.dot);
      this.dots(P, sq.n, cx, cy, s, r * 0.8, this.o.lid);
      this.dots(P, sq.n, cx, cy, s, r * 0.22, this.o.accent);
      return;
    }

    /* repair: form (2.4 s), hold, cut (1.7 s), refill (2.6 s), hold, then start over */
    const R = D.repair[0], F = R.form, Q = R.repair, s = m * 0.56, cx = W / 2, cy = H / 2, r = 0.33 * F.sp * s;
    if (!R.k) R.k = b64(R.keep, Uint8Array);
    const T1 = 2.4, T2 = T1 + 0.9, T3 = T2 + 1.7, T4 = T3 + 2.6, T5 = T4 + 2.2, x = reduced ? T4 + 1 : t % T5;
    this.ghost(F, cx, cy, s, 1);
    if (x < T2) { this.dots(seqAt(F, ease(clamp(x / T1)), q), F.n, cx, cy, s, r, this.o.dot); return; }
    if (x < T3) {
      const tb = x - T2, P = seqAt(F, 1, q), qx = R.cut[0], qy = R.cut[1], qr = R.cut[2], a = clamp(tb / 0.25);
      this.dots(P, F.n, cx, cy, s, r, this.o.dot, R.k, true);
      const g = clamp((tb - 0.25) / 0.9), fall = g * g * 0.9 * s;          /* the removed bots drop away */
      ctx.fillStyle = this.o.accent; ctx.globalAlpha = 1 - g; ctx.beginPath();
      for (let i = 0; i < F.n; i++) if (!R.k[i]) {
        const dx = P[2 * i] - qx, px = cx + (P[2 * i] + dx * g * 0.5) * s, py = cy - P[2 * i + 1] * s + fall * (0.6 + 0.8 * ((i * 37) % 11) / 11);
        ctx.moveTo(px + r, py); ctx.arc(px, py, r, 0, TAU);
      }
      ctx.fill(); ctx.globalAlpha = 1;
      ctx.strokeStyle = this.o.accent; ctx.lineWidth = Math.max(1, 0.008 * s);
      ctx.globalAlpha = a * (1 - clamp((tb - 1.2) / 0.5)); ctx.setLineDash([0.03 * s, 0.025 * s]);
      ctx.beginPath(); ctx.arc(cx + qx * s, cy - qy * s, qr * s * (1.25 - 0.25 * easeOut(a)), 0, TAU); ctx.stroke();
      ctx.setLineDash([]); ctx.globalAlpha = 1;
      return;
    }
    this.dots(seqAt(Q, ease(clamp((x - T3) / 2.6)), q), Q.n, cx, cy, s, r, this.o.dot);
  };

  return {
    mount: function (canvas, mode, opt) { return new Player(canvas, mode, opt); },
    reduced: reduced,
  };
})();
