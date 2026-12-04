/* Three small loops under the hero's claim, drawn as square bots: Heal, Flow, Carry.
   Bots in motion are orange and turn ink once they settle, as in the 2D swarm.

   MBIcons.mount([canvas, ...])   each canvas names its loop in data-icon (heal | flow | carry). Returns
                                  { setPaused(bool) }: one requestAnimationFrame loop draws all of them, and only
                                  while unpaused. With reduced motion each shows one still frame instead.
   MBIcons.paint(canvas, t)       draws a mounted canvas at t seconds into its loop (for checking frames by eye) */

window.MBIcons = (function () {
  'use strict';

  const reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const INK = '#15171B', MOVE = '#F26A1B', FLOOR = '#C9CED5', FILL = '#DCDFE5';
  const SIZE = 44, P = 4, B = 3;                 /* 44 px square: a bot every 4 px, 3 px across, an 11 by 11 grid */

  const clamp = function (u) { return u < 0 ? 0 : u > 1 ? 1 : u; };
  const inOut = function (u) { u = clamp(u); return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(2 - 2 * u, 3) / 2; };
  const easeOut = function (u) { u = clamp(u); return 1 - Math.pow(1 - u, 3); };
  const easeIn = function (u) { u = clamp(u); return u * u; };
  const lerp = function (a, b, u) { return a + (b - a) * u; };
  function cells(rows) {
    const out = [];
    rows.forEach(function (r, y) { for (let x = 0; x < r.length; x++) if (r[x] === 'X') out.push({ x: x, y: y }); });
    return out;
  }
  function random(seed) { return function () { seed = seed * 16807 % 2147483647; return (seed - 1) / 2147483646; }; }

  /* ---- Heal: a lizard loses its tail and a hind leg, and grows them back from the stump out ---- */
  const heal = (function () {
    const body = cells(['....XXX....', '....XXX....', '.X...X...X.', '..XXXXXXX..', '....XXX....', '....XXX....',
                        '..XXXXXXX..', '.X..XXX..X.', '.....X.....', '.....X.....', '....X......']);
    const lost = body.filter(function (c) { return c.y + 0.5 * c.x >= 8.5; });      /* a slanted cut across the hips */
    const kept = body.filter(function (c) { return lost.indexOf(c) < 0; });
    /* regrowth runs outward from the stump: each lost cell grows from a neighbour that is already back */
    let front = kept.slice(), depth = 0, left = lost.slice();
    while (left.length && depth < 20) {
      depth++;
      const next = [];
      left = left.filter(function (c) {
        const from = front.find(function (f) { return Math.abs(f.x - c.x) <= 1 && Math.abs(f.y - c.y) <= 1; });
        if (!from) return true;
        c.from = from; c.depth = depth; next.push(c); return false;
      });
      front = front.concat(next);
    }
    const R = random(11);
    lost.forEach(function (c) {                    /* knocked off down and to the right, each a little differently */
      const a = 0.62 + (R() - 0.5) * 0.9, d = 22 + R() * 10;
      c.dx = Math.cos(a) * d / P; c.dy = Math.sin(a) * d / P; c.lag = R() * 0.08;
    });
    const CUT = 0.8, FLY = 0.5, GROW = 1.85, STEP = 0.26, TRAVEL = 0.4;
    return {
      period: 4.4, still: 2.35,
      draw: function (t, bot) {
        kept.forEach(function (c) { bot(c.x, c.y, false); });
        lost.forEach(function (c) {
          const cut = t - CUT - c.lag, grow = t - GROW - (c.depth - 1) * STEP;
          if (cut < 0) return bot(c.x, c.y, false);
          if (cut < FLY) { const e = easeIn(cut / FLY); return bot(c.x + c.dx * e, c.y + c.dy * e, true); }
          if (grow < 0) return;
          if (grow < TRAVEL) { const e = easeOut(grow / TRAVEL); return bot(lerp(c.from.x, c.x, e), lerp(c.from.y, c.y, e), true); }
          bot(c.x, c.y, false);
        });
      }
    };
  })();

  /* ---- Flow: a loose, turning cloud streams into a crisp star, holds, and loosens again ---- */
  const flow = (function () {
    const star = cells(['.....X.....', '....XXX....', '....XXX....', 'XXXXXXXXXXX', '.XXXXXXXXX.', '..XXXXXXX..',
                        '...XXXXX...', '..XXXXXXX..', '..XXX.XXX..', '.XX.....XX.', '.X.......X.']);
    const R = random(5), C = 5, TURN = -0.95;      /* the cloud sits about 55 degrees round from the star */
    star.forEach(function (c) {
      const dx = c.x - C, dy = c.y - C, r = Math.hypot(dx, dy), a = Math.atan2(dy, dx);
      c.r = r; c.a = a;
      c.lr = Math.min(5.2, r * (0.9 + R() * 0.35) + R() * 1.2);   /* loose: further out or in, and uneven */
      c.la = a + TURN + (R() - 0.5) * 0.7;
      c.in = R() * 0.45; c.out = R() * 0.3; c.ph = R() * 6.283;
    });
    const IN = 1.1, HOLD = 2.9, OUT = 0.9, PERIOD = 4.6;
    function at(c, u, wob) {                       /* u: 0 loose, 1 in the star. Turns as it goes, so the cloud swirls in */
      const r = lerp(c.lr, c.r, u), a = lerp(c.la, c.a, u), w = wob * 0.35;
      return [C + Math.cos(a) * r + Math.cos(c.ph) * w, C + Math.sin(a) * r + Math.sin(c.ph) * w];
    }
    return {
      period: PERIOD, still: 1.4,
      draw: function (t, bot) {
        star.forEach(function (c) {
          const leave = c.in, arrive = c.in + IN, go = HOLD + c.out, back = go + OUT;
          let u, wob = 0, moving = true;
          if (t < leave || t >= back) {              /* loose: drifting a little, so still orange */
            const from = back - PERIOD, s = ((t < leave ? t : t - PERIOD) - from) / (leave - from);
            u = 0; wob = Math.sin(Math.PI * clamp(s));
          } else if (t < arrive) u = inOut((t - leave) / IN);
          else if (t < go) { u = 1; moving = false; }
          else u = 1 - inOut((t - go) / OUT);
          const p = at(c, u, wob);
          bot(p[0], p[1], moving);
        });
      }
    };
  })();

  /* ---- Carry, from the side: three bots slide under a box, lift it, carry it across, set it down and go back.
     The next run comes back the other way. ---- */
  const carry = (function () {
    const FLOOR_Y = 35, LEG = 5, BOX_H = 16, BOX_W = 22, BOT = 4, LIFT = 2;
    const BOX_A = 1, BOX_B = 21;                                   /* the box's left edge, before and after */
    const PARK = [27, 33, 39], UNDER = [3, 9, 15], LEAVE = [1, 7, 13];
    const LEG_T = 4;
    function leg(t, rect, flip) {
      const X = function (x, w) { return flip ? SIZE - x - w : x; };
      const lift = inOut((t - 1.3) / 0.25) - inOut((t - 2.85) / 0.25);
      const along = inOut((t - 1.6) / 1.2);
      const bx = lerp(BOX_A, BOX_B, along), up = lift * LIFT;
      rect(X(0, SIZE), FLOOR_Y, SIZE, 1, FLOOR);
      /* the box: pale, outlined, on two short legs */
      const top = FLOOR_Y - LEG - BOX_H - up;
      rect(X(bx, BOX_W), top, BOX_W, BOX_H, FILL);
      rect(X(bx, BOX_W), top, BOX_W, 1.5, INK); rect(X(bx, BOX_W), top + BOX_H - 1.5, BOX_W, 1.5, INK);
      rect(X(bx, 1.5), top, 1.5, BOX_H, INK); rect(X(bx + BOX_W - 1.5, 1.5), top, 1.5, BOX_H, INK);
      rect(X(bx, 2), top + BOX_H, 2, LEG, INK, true); rect(X(bx + BOX_W - 2, 2), top + BOX_H, 2, LEG, INK, true);
      for (let i = 0; i < 3; i++) {
        const lead = i * 0.09;                                     /* the front bot goes first */
        const goIn = inOut((t - 0.35 - lead) / 0.8), goOut = inOut((t - 3.0 - lead) / 0.75);
        let x;
        if (t < 1.6) x = lerp(PARK[i], BOX_A + UNDER[i], goIn);
        else if (t < 3.0) x = bx + UNDER[i];
        else x = lerp(BOX_B + UNDER[i], LEAVE[i], goOut);
        const h = BOT + up, moving = (goIn > 0 && goOut < 1);
        rect(X(x, BOT), FLOOR_Y - h, BOT, h, moving ? MOVE : INK);
      }
    }
    return {
      period: LEG_T * 2, still: 2.1,
      draw: function (t, bot, rect) { if (t < LEG_T) leg(t, rect, false); else leg(t - LEG_T, rect, true); }
    };
  })();

  const KINDS = { heal: heal, flow: flow, carry: carry };

  /* draw one frame: floor first, then ink, then bots in motion, then anything in front (the box's legs) */
  function paint(ic, t) {
    const g = ic.g, d = ic.d, k = ic.k, layers = { floor: [], fill: [], ink: [], move: [], front: [] };
    t = ((t % k.period) + k.period) % k.period;
    const rect = function (x, y, w, h, colour, front) {
      layers[front ? 'front' : colour === MOVE ? 'move' : colour === FLOOR ? 'floor' : colour === FILL ? 'fill' : 'ink'].push(x, y, w, h);
    };
    const bot = function (cx, cy, moving) { rect(cx * P + 0.5, cy * P + 0.5, B, B, moving ? MOVE : INK); };
    k.draw(t, bot, rect);
    g.clearRect(0, 0, ic.c.width, ic.c.height);
    [['floor', FLOOR], ['fill', FILL], ['ink', INK], ['move', MOVE], ['front', INK]].forEach(function (l) {
      const a = layers[l[0]];
      if (!a.length) return;
      g.fillStyle = l[1];
      for (let i = 0; i < a.length; i += 4) {
        const x = Math.round(a[i] * d), y = Math.round(a[i + 1] * d);
        g.fillRect(x, y, Math.round((a[i] + a[i + 2]) * d) - x, Math.round((a[i + 1] + a[i + 3]) * d) - y);
      }
    });
  }

  const mounted = new Map();
  function mount(canvases) {
    const icons = [];
    canvases.forEach(function (c) {
      const k = KINDS[c.dataset.icon];
      if (!k) return;
      const d = Math.min(3, Math.max(1, Math.round(window.devicePixelRatio || 1)));
      c.width = SIZE * d; c.height = SIZE * d;
      const ic = { c: c, g: c.getContext('2d'), d: d, k: k, shift: icons.length * 1.3 };
      icons.push(ic); mounted.set(c, ic);
      paint(ic, reduced ? k.still : ic.shift);
    });
    let raf = 0, paused = true, t0 = performance.now();
    function frame(now) {
      raf = 0;
      if (paused) return;
      const t = (now - t0) / 1000;
      icons.forEach(function (ic) { paint(ic, t + ic.shift); });
      raf = requestAnimationFrame(frame);
    }
    return {
      setPaused: function (p) {
        p = p || reduced;
        if (p === paused) return;
        paused = p;
        if (!p && !raf) raf = requestAnimationFrame(frame);
      }
    };
  }

  return {
    mount: mount,
    paint: function (c, t) { const ic = mounted.get(c); if (ic) paint(ic, t); }
  };
})();
