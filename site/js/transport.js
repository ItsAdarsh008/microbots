/* The first job, drawn: floor bots carrying loads between a charging dock, an aisle and a set-down area.

   These are concept animations. The motion is scripted to show what the hardware is meant to do.
   Nothing here is simulated and nothing here is a result: the bots don't exist yet. The page says so next to it.

   Five scenes, one stage:
     0  carry    gather under a pallet, carry it round the corner, set it down, scatter
     1  die      one bot stops mid-carry; a spare leaves the dock and takes its place
     2  sizes    a parcel, a crate and a pallet at once, each with as many bots as its footprint takes
     3  shapes   a plank, a drum and an L-shaped load
     4  swap     bots swap out to recharge, one at a time, while the load keeps moving

   MBTransport.mount(canvas, { scene, labels })  ->  { paused, setPaused(bool), setScene(i) } */

window.MBTransport = (function () {
  'use strict';

  const TAU = Math.PI * 2, W = 1000, H = 560, R = 11.5, GAP = 27;
  const INK = '#15171B', BODY = '#1B1D22', LID = '#F3F4F6', ACC = '#F26A1B', LINE = '#E3E6EB', SOFT = '#C9CED5', MID = '#8D939C';
  const reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const ease = u => (u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2);
  const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
  const lerp = (a, b, u) => a + (b - a) * u;

  /* ---------------------------------------------------------------- floor */
  const DOCK = { x: 34, y: 96, w: 164, h: 368 };
  const RACK = { x: 290, y: 70, w: 396, h: 236 };
  const AISLE_Y = 432, AISLE_X = 846;            /* centre lines of the bottom and right aisles */

  /* a rounded path through a list of points, walked by arc length */
  function makePath(pts, rad) {
    const out = [pts[0]];
    for (let i = 1; i < pts.length - 1; i++) {
      const P = pts[i - 1], V = pts[i], N = pts[i + 1];
      const a = Math.hypot(P.x - V.x, P.y - V.y), b = Math.hypot(N.x - V.x, N.y - V.y);
      if (a < 1 || b < 1) continue;
      const r = Math.min(rad, a / 2, b / 2);
      const A = { x: V.x + (P.x - V.x) / a * r, y: V.y + (P.y - V.y) / a * r };
      const B = { x: V.x + (N.x - V.x) / b * r, y: V.y + (N.y - V.y) / b * r };
      for (let k = 0; k <= 8; k++) {
        const u = k / 8, m = 1 - u;
        out.push({ x: m * m * A.x + 2 * m * u * V.x + u * u * B.x, y: m * m * A.y + 2 * m * u * V.y + u * u * B.y });
      }
    }
    out.push(pts[pts.length - 1]);
    const d = [0];
    for (let i = 1; i < out.length; i++) d.push(d[i - 1] + Math.hypot(out[i].x - out[i - 1].x, out[i].y - out[i - 1].y));
    const len = d[d.length - 1] || 1;
    return {
      len: len,
      at: function (s) {
        const t = clamp(s, 0, 1) * len;
        let i = 1; while (i < d.length - 1 && d[i] < t) i++;
        const f = (t - d[i - 1]) / Math.max(1e-6, d[i] - d[i - 1]);
        return { x: lerp(out[i - 1].x, out[i].x, f), y: lerp(out[i - 1].y, out[i].y, f) };
      }
    };
  }
  /* how a bot walks between two points without crossing the shelving: anything above the bottom aisle
     drops into the aisle first, on its own side */
  function walk(a, b, lane) {
    const pts = [a], high = p => p.y < 330, y = AISLE_Y + lane;
    if (high(a)) pts.push({ x: a.x < 480 ? 246 : a.x, y: y });
    if (high(b)) pts.push({ x: b.x < 480 ? 246 : b.x, y: y });
    pts.push(b);
    return makePath(pts, 22);
  }

  /* ----------------------------------------------------------------- bots */
  const bots = [];
  for (let i = 0; i < 40; i++) {
    const col = i % 4, row = Math.floor(i / 4);
    bots.push({ id: i, x: DOCK.x + 32 + col * 33.5, y: DOCK.y + 34 + row * 33.4 });
  }
  /* nearest the dock's open side first, so teams leave without crossing each other */
  const order = bots.slice().sort((p, q) => q.x - p.x || p.y - q.y).map(b => b.id);

  /* ---------------------------------------------------------------- loads */
  function grid(c, r) {
    const s = [];
    for (let j = 0; j < r; j++) for (let i = 0; i < c; i++) s.push({ ox: (i - (c - 1) / 2) * GAP, oy: (j - (r - 1) / 2) * GAP });
    return s;
  }
  function box(c, r, a, b) { return { kind: 'box', w: c * GAP + 10, h: r * GAP + 6, slots: grid(c, r), a: a, b: b }; }
  function drum(a, b) {
    const s = [{ ox: 0, oy: 0 }];
    for (let k = 0; k < 6; k++) s.push({ ox: Math.cos(k * TAU / 6) * GAP, oy: Math.sin(k * TAU / 6) * GAP });
    return { kind: 'drum', r: GAP + 17, w: 2 * (GAP + 17), h: 2 * (GAP + 17), slots: s, a: a, b: b };
  }
  function ell(a, b) {                         /* an L: five by four cells with the top right corner missing */
    const s = grid(5, 4).filter(function (p, k) { const i = k % 5, j = Math.floor(k / 5); return i < 2 || j >= 2; });
    return { kind: 'ell', w: 5 * GAP + 10, h: 4 * GAP + 6, slots: s, a: a, b: b };
  }

  const SCENES = [
    { name: 'carry', carry: 4.4, marks: true, loads: [box(6, 4, { x: 420, y: AISLE_Y }, { x: AISLE_X, y: 170 })],
      alt: 'Seen from above: bots leave a charging dock, gather under a pallet, carry it along an aisle and round a corner without turning, set it down and return to the dock.' },
    { name: 'die', carry: 4.6, marks: true, extra: 'die', loads: [box(6, 4, { x: 420, y: AISLE_Y }, { x: AISLE_X, y: 170 })],
      alt: 'Seen from above: one bot under the pallet stops working mid-carry. The pallet keeps moving, and a spare bot leaves the dock and takes the empty place.' },
    { name: 'sizes', carry: 4.8, loads: [
        box(2, 2, { x: 652, y: AISLE_Y + 22 }, { x: AISLE_X, y: 66 }),
        box(3, 3, { x: 536, y: AISLE_Y + 8 }, { x: AISLE_X, y: 166 }),
        box(6, 4, { x: 372, y: AISLE_Y }, { x: AISLE_X, y: 292 })],
      alt: 'Seen from above: three teams of bots carry a small parcel, a crate and a pallet at the same time. Each load has as many bots under it as its footprint takes.' },
    { name: 'shapes', carry: 4.8, loads: [
        box(8, 1, { x: 690, y: AISLE_Y + 34 }, { x: AISLE_X, y: 58 }),
        drum({ x: 520, y: AISLE_Y + 6 }, { x: AISLE_X, y: 150 }),
        ell({ x: 366, y: AISLE_Y }, { x: AISLE_X, y: 276 })],
      alt: 'Seen from above: bots carry a long plank, a round drum and an L-shaped load, filling whatever outline each one has.' },
    { name: 'swap', carry: 5.8, marks: true, extra: 'swap', loads: [box(6, 4, { x: 420, y: AISLE_Y }, { x: AISLE_X, y: 170 })],
      alt: 'Seen from above: while a pallet is being carried, bots leave one at a time for the charging dock and fresh ones slide in to replace them. The pallet never stops.' },
  ];

  /* give every load a route, a team, and each team member its two walks (dock to pickup, dock to set-down) */
  SCENES.forEach(function (sc) {
    let next = 0;
    sc.loads.forEach(function (L, li) {
      L.i = li;
      L.path = makePath([L.a, { x: L.b.x, y: L.a.y }, L.b], 96);
      const ids = order.slice(next, next + L.slots.length); next += L.slots.length;
      const team = ids.map(i => bots[i]).sort((p, q) => p.y - q.y || p.x - q.x);
      const slots = L.slots.slice().sort((p, q) => p.oy - q.oy || p.ox - q.ox);
      L.team = team.map(function (b, k) {
        const s = slots[k], lane = s.oy * 0.7 + li * 3;
        return {
          bot: b, slot: s, lag: k / team.length * 0.3,
          toA: walk(b, { x: L.a.x + s.ox, y: L.a.y + s.oy }, lane),
          toB: walk(b, { x: L.b.x + s.ox, y: L.b.y + s.oy }, lane)
        };
      });
    });
    sc.spares = order.slice(next).map(i => bots[i]).sort((p, q) => q.y - p.y);     /* lowest in the dock first */
  });

  /* ------------------------------------------------------------ one frame */
  function timeline(sc, fromB) {
    const g = fromB ? 3.2 : 2.1, s = fromB ? 2.1 : 3.2;          /* the walk to the far end is the long one */
    const t = [0.6, g, 0.5, sc.carry, 0.5, s, 0.6], at = [0];
    t.forEach(function (x, i) { at.push(at[i] + x); });
    return at;                                                   /* [wait, gather, lift, carry, lower, scatter, rest, end] */
  }

  function Player(canvas, opt) {
    this.c = canvas; this.ctx = canvas.getContext('2d'); this.o = opt || {};
    this.scene = this.o.scene || 0; this.t = 0; this.fade = 1;
    this.paused = false; this.visible = false; this.raf = 0; this.last = 0;
    const self = this;
    this.frame = function (now) {
      self.raf = 0;
      const dt = Math.min(0.1, (now - self.last) / 1000 || 0); self.last = now;
      if (!self.paused && !reduced) self.t += dt;
      self.fade = Math.min(1, self.fade + dt * 1.8);              /* a crossfade of about half a second */
      self.draw();
      if (self.visible && ((!self.paused && !reduced) || self.fade < 1)) self.raf = requestAnimationFrame(self.frame);
    };
    if ('ResizeObserver' in window) new ResizeObserver(function () { self.size(); self.kick(); }).observe(canvas);
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (es) { self.visible = es[0].isIntersecting; if (self.visible) self.kick(); }, { rootMargin: '100px' }).observe(canvas);
    } else { this.visible = true; }
    canvas.setAttribute('aria-label', SCENES[this.scene].alt);
    this.size(); this.kick();
  }
  Player.prototype.size = function () {
    const r = this.c.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
    if (this.c.width !== w || this.c.height !== h) { this.c.width = w; this.c.height = h; }
  };
  Player.prototype.kick = function () { if (!this.raf) { this.last = performance.now(); this.raf = requestAnimationFrame(this.frame); } };
  Player.prototype.setPaused = function (p) { this.paused = p; if (!p) this.kick(); };
  Player.prototype.setScene = function (i) {
    i = clamp(i, 0, SCENES.length - 1);
    if (i === this.scene) return;
    /* keep the last frame and fade it out over the new scene: the floor is the same in every scene,
       so it stays put while the bots and routes blend from one scene to the next */
    if (!reduced && this.c.width > 1) {
      const snap = this.snap || (this.snap = document.createElement('canvas'));
      snap.width = this.c.width; snap.height = this.c.height;
      const g = snap.getContext('2d'); g.clearRect(0, 0, snap.width, snap.height);
      g.drawImage(this.c, 0, 0);                                  /* includes any crossfade still under way */
      this.snapOn = true;
    }
    this.scene = i; this.t = 0; this.fade = 0;
    this.c.setAttribute('aria-label', SCENES[i].alt);
    this.kick();
  };

  Player.prototype.draw = function () {
    const ctx = this.ctx, k = Math.min(this.c.width / W, this.c.height / H), sc = SCENES[this.scene];
    const vis = this.snapOn ? 1 : this.fade;                     /* with a crossfade, the new scene draws in full underneath */
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, this.c.width, this.c.height);
    ctx.setTransform(k, 0, 0, k, (this.c.width - W * k) / 2, (this.c.height - H * k) / 2);

    /* which leg of the loop (out, then back), and how far into it */
    let t = this.t, leg = 0, at = timeline(sc, false);
    if (reduced) t = at[3] + sc.carry * 0.6;
    else for (;;) { at = timeline(sc, leg % 2 === 1); if (t < at[7]) break; t -= at[7]; leg++; }
    const fromB = leg % 2 === 1;
    /* where we are in the loop, for the page's captions: the phase (0 wait, 1 gather, 2 lift, 3 carry, 4 lower,
       5 scatter, 6 rest) plus how far through it, so 3.5 is halfway through the carry */
    let ph = 0; while (ph < 6 && t >= at[ph + 1]) ph++;
    this.clock = ph + clamp((t - at[ph]) / (at[ph + 1] - at[ph]), 0, 1);
    if (this.o.onTick) this.o.onTick(this.clock, this.scene);
    const prog = (i, tt) => clamp(((tt === undefined ? t : tt) - at[i]) / (at[i + 1] - at[i]), 0, 1);
    const n = sc.loads.length, gap = 0.13, span = 1 - gap * (n - 1);
    const travel = (L, tt) => {                       /* loads in a convoy leave one after another, leader first */
      const turn = fromB ? n - 1 - L.i : L.i, u = ease(clamp((prog(3, tt) - turn * gap) / span, 0, 1));
      return fromB ? 1 - u : u;
    };
    const lift = ease(clamp(prog(2) - prog(4), 0, 1));
    const where = (L, tt) => L.path.at(travel(L, tt));
    const rest = prog(6);

    drawFloor(ctx, sc, this.o.labels !== false);

    /* every bot's place this frame: normal, tired (off to charge) or dead */
    const normal = [], tired = [], dead = [], ghost = [];
    const busy = {};
    sc.loads.forEach(function (L) {
      const p = where(L);
      L.team.forEach(function (m) {
        busy[m.bot.id] = true;
        let q;
        if (t < at[2]) q = (fromB ? m.toB : m.toA).at(ease(clamp((prog(1) - m.lag) / 0.7, 0, 1)));
        else if (t < at[5]) q = { x: p.x + m.slot.ox, y: p.y + m.slot.oy };
        else q = (fromB ? m.toA : m.toB).at(1 - ease(clamp((prog(5) - m.lag) / 0.7, 0, 1)));
        m.now = q;
      });
    });

    if (sc.extra === 'die') {
      /* one bot stops. The load goes on; a spare takes the empty place. */
      const L = sc.loads[0], victim = L.team[(leg % 2) ? 14 : 9], spare = sc.spares[leg % 3];
      const td = at[3] + sc.carry * (fromB ? 0.5 : 0.42), ts = td + 0.3, dur = 1.9;
      busy[spare.id] = true;
      if (t >= td) {
        const pd = where(L, td), spot = { x: pd.x + victim.slot.ox, y: pd.y + victim.slot.oy };
        if (t < at[6]) dead.push([spot.x, spot.y, 1]); else dead.push([spot.x, spot.y, 1 - rest]);
        const seat = victim.now;                                  /* where the victim would be riding or walking home */
        victim.now = null;
        if (t < ts) normal.push([spare.x, spare.y]);
        else if (t < ts + dur && t < at[5]) {
          const q = walk(spare, seat, 12).at(ease((t - ts) / dur));
          normal.push([q.x, q.y]);
        } else normal.push([seat.x, seat.y]);
        if (t >= at[6]) ghost.push([spare.x, spare.y, rest]);     /* a replacement arrives for the empty dock place */
      } else normal.push([spare.x, spare.y]);
    }

    if (sc.extra === 'swap') {
      /* eight bots, one after another, peel off to charge while a fresh one slides in */
      const L = sc.loads[0], pick = [0, 23, 5, 18, 2, 21, 9, 14], dur = 2.0;
      pick.forEach(function (si, j) {
        const m = L.team[si], fresh = sc.spares[j], t0 = at[3] + 0.4 + j * 0.42;
        busy[fresh.id] = true;
        if (t < t0 - 0.25) { normal.push([fresh.x, fresh.y]); return; }
        const seat = m.now;
        if (t < at[5]) {
          /* the fresh bot heads for a place that is itself moving */
          const u = ease(clamp((t - (t0 - 0.25)) / dur, 0, 1));
          const p = walk(fresh, seat, (j - 4) * 5).at(u);
          normal.push([p.x, p.y]);
          if (t >= t0) {                                          /* the tired one leaves from where it was at t0 */
            const pd = where(L, t0), from = { x: pd.x + m.slot.ox, y: pd.y + m.slot.oy };
            const q = walk(from, fresh, (j - 4) * 5 + 14).at(ease(clamp((t - t0) / (dur + 0.4), 0, 1)));
            tired.push([q.x, q.y]); m.now = null;
          }
        } else {                                                  /* after set-down they have simply traded dock places */
          normal.push([seat.x, seat.y]); tired.push([fresh.x, fresh.y]); m.now = null;
        }
      });
    }

    sc.loads.forEach(function (L) { L.team.forEach(function (m) { if (m.now) normal.push([m.now.x, m.now.y]); }); });
    bots.forEach(function (b) { if (!busy[b.id]) normal.push([b.x, b.y]); });

    ctx.globalAlpha = vis;
    pass(ctx, normal.concat(tired), 2, 3.5, R + 0.6, 'rgba(15,18,28,0.16)');
    pass(ctx, normal, 0, 0, R, BODY); pass(ctx, normal, 0, 0, R * 0.8, LID); pass(ctx, normal, 0, 0, R * 0.24, ACC);
    pass(ctx, tired, 0, 0, R, MID); pass(ctx, tired, 0, 0, R * 0.8, '#E3E6EB');
    ghost.forEach(function (g) {
      ctx.globalAlpha = vis * g[2];
      pass(ctx, [g], 0, 0, R, BODY); pass(ctx, [g], 0, 0, R * 0.8, LID); pass(ctx, [g], 0, 0, R * 0.24, ACC);
    }, this);
    dead.forEach(function (d) {
      ctx.globalAlpha = vis * d[2];
      pass(ctx, [d], 0, 0, R, MID); pass(ctx, [d], 0, 0, R * 0.8, '#E3E6EB');
      ctx.strokeStyle = ACC; ctx.lineWidth = 3; ctx.lineCap = 'round'; ctx.beginPath();
      ctx.moveTo(d[0] - 4.5, d[1] - 4.5); ctx.lineTo(d[0] + 4.5, d[1] + 4.5); ctx.moveTo(d[0] + 4.5, d[1] - 4.5); ctx.lineTo(d[0] - 4.5, d[1] + 4.5); ctx.stroke();
    }, this);
    ctx.globalAlpha = vis;

    /* the loads ride on top */
    sc.loads.forEach(function (L) { drawLoad(ctx, L, where(L), lift); });
    ctx.globalAlpha = 1;

    /* the scene before, fading out on top */
    if (this.snapOn) {
      if (this.fade >= 1 || this.snap.width !== this.c.width || this.snap.height !== this.c.height) this.snapOn = false;
      else { ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.globalAlpha = 1 - ease(this.fade); ctx.drawImage(this.snap, 0, 0); ctx.globalAlpha = 1; }
    }
  };

  /* -------------------------------------------------------------- drawing */
  function drawFloor(ctx, sc, labels) {
    ctx.lineWidth = 1; ctx.strokeStyle = LINE; ctx.beginPath();
    for (let x = 0; x <= W; x += 40) { ctx.moveTo(x, 0); ctx.lineTo(x, H); }
    for (let y = 0; y <= H; y += 40) { ctx.moveTo(0, y); ctx.lineTo(W, y); }
    ctx.stroke();

    ctx.fillStyle = '#E6E9EE'; round(ctx, RACK.x, RACK.y, RACK.w, RACK.h, 10); ctx.fill();
    ctx.save(); round(ctx, RACK.x, RACK.y, RACK.w, RACK.h, 10); ctx.clip();
    ctx.strokeStyle = '#D5D9E0'; ctx.lineWidth = 2; ctx.beginPath();
    for (let x = RACK.x - RACK.h; x < RACK.x + RACK.w; x += 22) { ctx.moveTo(x, RACK.y + RACK.h); ctx.lineTo(x + RACK.h, RACK.y); }
    ctx.stroke(); ctx.restore();

    sc.loads.forEach(function (L) {                       /* each load's route, and where it starts and ends */
      ctx.strokeStyle = SOFT; ctx.lineWidth = 2; ctx.setLineDash([3, 9]); ctx.beginPath();
      for (let i = 0; i <= 50; i++) { const p = L.path.at(i / 50); if (i) ctx.lineTo(p.x, p.y); else ctx.moveTo(p.x, p.y); }
      ctx.stroke();
      ctx.setLineDash([8, 7]); ctx.strokeStyle = MID; ctx.lineWidth = 1.5;
      [L.a, L.b].forEach(function (z) { outline(ctx, L, z, 1, 11); ctx.stroke(); });
      ctx.setLineDash([]);
    });

    ctx.strokeStyle = INK; ctx.lineWidth = 1.5; round(ctx, DOCK.x, DOCK.y, DOCK.w, DOCK.h, 12); ctx.stroke();
    if (!labels) return;
    ctx.font = '600 17px "IBM Plex Sans", system-ui, sans-serif'; ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = MID; ctx.fillText('Shelving', RACK.x + 16, RACK.y + 30);
    ctx.fillStyle = INK; ctx.fillText('Charging dock', DOCK.x, DOCK.y - 12);
    if (sc.marks) {
      const L = sc.loads[0];
      ctx.fillText('A', L.a.x - L.w / 2 - 11, L.a.y + L.h / 2 + 32);
      ctx.fillText('B', L.b.x + L.w / 2 + 20, L.b.y - L.h / 2 + 2);
    }
  }
  /* the outline of a load at p, scaled by s and grown by pad */
  function outline(ctx, L, p, s, pad) {
    const w = L.w * s + 2 * pad, h = L.h * s + 2 * pad;
    if (L.kind === 'drum') { ctx.beginPath(); ctx.arc(p.x, p.y, L.r * s + pad, 0, TAU); ctx.closePath(); return; }
    if (L.kind === 'ell') {
      const x0 = p.x - w / 2, y0 = p.y - h / 2, xs = x0 + (2 * GAP + 8) * s + 2 * pad, ys = y0 + (2 * GAP + 2) * s;
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(xs, y0); ctx.lineTo(xs, ys); ctx.lineTo(x0 + w, ys);
      ctx.lineTo(x0 + w, y0 + h); ctx.lineTo(x0, y0 + h); ctx.closePath(); return;
    }
    round(ctx, p.x - w / 2, p.y - h / 2, w, h, 9);
  }
  function drawLoad(ctx, L, p, lift) {
    const s = 1 + 0.035 * lift, a = ctx.globalAlpha;
    ctx.lineJoin = 'round';
    ctx.fillStyle = 'rgba(15,18,28,' + (0.07 + 0.09 * lift) + ')';
    outline(ctx, L, { x: p.x + 5 + 7 * lift, y: p.y + 7 + 9 * lift }, s, 0); ctx.fill();
    ctx.fillStyle = 'rgba(255,255,255,0.74)'; outline(ctx, L, p, s, 0); ctx.fill();
    ctx.strokeStyle = INK; ctx.lineWidth = 2.5; outline(ctx, L, p, s, 0); ctx.stroke();
    ctx.globalAlpha = a;
    if (L.kind === 'box' && L.h > 50) {                   /* a strap, so boxes read as loads */
      ctx.strokeStyle = ACC; ctx.lineWidth = 6; ctx.beginPath();
      ctx.moveTo(p.x - L.w * s / 2 + 2, p.y); ctx.lineTo(p.x + L.w * s / 2 - 2, p.y); ctx.stroke();
    }
    if (L.kind === 'drum') { ctx.strokeStyle = ACC; ctx.lineWidth = 5; ctx.beginPath(); ctx.arc(p.x, p.y, L.r * s * 0.62, 0, TAU); ctx.stroke(); }
  }
  function round(ctx, x, y, w, h, r) {
    ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  }
  function pass(ctx, pos, dx, dy, r, colour) {
    if (!pos.length) return;
    ctx.fillStyle = colour; ctx.beginPath();
    for (let i = 0; i < pos.length; i++) { const x = pos[i][0] + dx, y = pos[i][1] + dy; ctx.moveTo(x + r, y); ctx.arc(x, y, r, 0, TAU); }
    ctx.fill();
  }

  return { mount: function (canvas, opt) { return new Player(canvas, opt); }, scenes: SCENES.length, reduced: reduced };
})();
