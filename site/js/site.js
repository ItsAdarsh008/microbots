/* Wires the page together:
   - the hero: switches between the 3D simulator and the 2D swarm. The 3D side is a recorded clip,
     replaced by the live simulator when the browser can run it smoothly
   - the lizard: the live particle swarm, loaded when it comes near the screen
   - recorded swarm playback, and the carrying story that changes scene as you scroll
   - the lab notebook and reading list, built from js/content.js */

(function () {
  'use strict';

  const MB = window.MB;
  const reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));

  function el(tag, cls, html) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html !== undefined) e.innerHTML = html;
    return e;
  }
  function onScreen(node, fn, margin) {          /* fn(true|false) as the node enters and leaves the screen */
    if (!('IntersectionObserver' in window)) { fn(true); return; }
    new IntersectionObserver(function (es) { fn(es[0].isIntersecting); }, { rootMargin: margin || '0px' }).observe(node);
  }

  /* the live simulators sit in frames, which swallow the wheel: they pass it up, and it scrolls the page from here */
  function wheelFromFrame(dy) { window.scrollBy({ top: dy, behavior: 'instant' }); }

  /* ================================================================== hero */
  const SHAPE = { 'emoji star': 'Star', 'emoji snowflake': 'Snowflake', 'emoji ring': 'Ring', 'emoji bone': 'Bone', 'held-out #5': 'Flower', 'held-out #17': 'Crescent' };
  const BUILD = { arch: 'Arch', dome: 'Dome', bridge: 'Bridge', spiral: 'Staircase', pyramid: 'Pyramid', text: 'Your word', k: 'Letter K', table: 'Table', short: 'Short bridge', wall: 'Wall', smallarch: 'Small arch', tower: 'Tower', truss: 'Truss bridge' };

  function wireHero() {
    const hero = $('#build'), stage = $('#hero-stage'), clip = $('#hero-clip'), go = $('#go-live'), liveBox = $('#controls-live');
    if (!hero) return;
    const doing = $('#hud-doing'), shape = $('#hud-shape'), botsN = $('#hud-bots'), liveOnly = $$('.live-only', hero), bar = $('.switch-bar', hero);
    const desktop = window.matchMedia('(pointer: fine)').matches && window.innerWidth >= 900;
    const DUR = { '3d': 12000, '2d': 10600 };
    let frame = null, mode = 'clip', visible = true, loaded = false, ready = false;
    let scene = '3d', auto = !reduced, timer = 0, shapeNow = '', wordNow = '', wordQueued = '';
    let flat = null, last3d = null;

    /* ---- the 2D scene: recorded swarm, drawn as bots on the same floor ---- */
    const flatCanvas = $('#hero-2d');
    if (flatCanvas && window.MBSwarm) {
      flat = window.MBSwarm.mount(flatCanvas, 'hero', {
        dot: '#15171B', accent: '#F26A1B', floor: true, cx: desktop ? 0.62 : 0.5, cy: desktop ? 0.49 : 0.5, scale: desktop ? 0.42 : 0.5,
        onShape: function (name) { shapeNow = SHAPE[name] || name; if (scene === '2d') paint(); }
      });
      flat.setPaused(true);
    }

    function send(cmd, value) { if (frame && frame.contentWindow) frame.contentWindow.postMessage({ mb: 'cmd', cmd: cmd, value: value }, '*'); }
    function playClip(on) {
      if (!clip) return;
      if (on && !reduced) { const p = clip.play(); if (p && p.catch) p.catch(function () {}); } else clip.pause();
    }
    /* run whichever scene is showing, and only while the hero is on screen */
    function run() {
      const on3 = visible && scene === '3d', on2 = visible && scene === '2d';
      if (mode === 'live') { send(on3 ? 'wake' : 'sleep'); playClip(false); }
      else playClip(on3);
      if (flat) flat.setPaused(!on2);
    }
    function paint() {
      $$('[data-scene]', $('.hero-switch')).forEach(function (b) { b.setAttribute('aria-pressed', String(b.dataset.scene === scene)); });
      if (scene === '2d') {
        botsN.textContent = '256'; doing.textContent = 'shape'; shape.textContent = shapeNow || 'Star';
      } else if (mode === 'live' && last3d) {
        botsN.textContent = last3d.bots.toLocaleString();
        doing.textContent = (last3d.title || 'building').replace(/ \(.*$/, '').toLowerCase();
        shape.textContent = last3d.shape === 'text' && wordNow ? wordNow : BUILD[last3d.shape] || last3d.shape;
      } else {
        botsN.textContent = '902'; doing.textContent = 'shape'; shape.textContent = 'Arch';
      }
    }
    let fill = null;
    function schedule() {
      clearTimeout(timer);
      if (fill) { fill.cancel(); fill = null; }
      if (!auto || !visible || document.hidden) { bar.classList.toggle('is-off', !auto); return; }
      /* restart the progress line (an animation object, not a class toggle: that forced a layout of the whole page) */
      const line = bar.firstElementChild;
      if (line && line.animate) fill = line.animate([{ transform: 'scaleX(0)' }, { transform: 'scaleX(1)' }], { duration: DUR[scene], easing: 'linear', fill: 'forwards' });
      timer = setTimeout(function () { show(scene === '3d' ? '2d' : '3d'); }, DUR[scene]);
    }
    /* coming back to 3D, its clip or simulator has been asleep, and its first frames are slow (the video decoder
       restarts from a keyframe, the simulator re-renders its shadows). Wake it while the 2D scene is still showing
       and still moving, and fade across once it is actually running, or after 400 ms at most. */
    let warming = 0, ticket = 0;
    function show(next) {
      clearTimeout(warming);
      const mine = ++ticket;                        /* a newer switch (say, straight back to 2D) cancels this one */
      if (next === '3d' && scene === '2d' && visible && !reduced) {
        const go = function () { if (mine !== ticket) return; ticket++; clearTimeout(warming); flip(next); };
        if (mode === 'live') { send('wake'); warming = setTimeout(go, 180); return; }
        if (clip) {
          clip.addEventListener('playing', function () { setTimeout(go, 60); }, { once: true });
          const p = clip.play(); if (p && p.catch) p.catch(go);
        }
        warming = setTimeout(go, 400);
        return;
      }
      flip(next);
    }
    function flip(next) {
      scene = next; hero.dataset.scene = next;
      paint(); run(); schedule();
    }
    function takeOver() { if (auto) { auto = false; schedule(); } }     /* once someone drives, stop switching for them */

    $$('[data-scene]', $('.hero-switch')).forEach(function (b) {
      b.addEventListener('click', function () { takeOver(); show(b.dataset.scene); });
    });
    stage.addEventListener('pointerdown', takeOver);
    onScreen(hero, function (v) { visible = v; run(); schedule(); });
    /* always open on 3D: the countdown doesn't run in a background tab, and a viewer arriving at the tab (or coming
       back to the page from history) starts on 3D again, until they drive it themselves */
    function startOver() { if (!auto) return; if (scene !== '3d') show('3d'); else schedule(); }
    document.addEventListener('visibilitychange', function () { if (document.hidden) schedule(); else startOver(); });
    window.addEventListener('pageshow', function (e) { if (e.persisted) startOver(); });

    /* ---- the 3D scene: clip first, the live simulator when it can keep up ---- */
    function load() {
      if (frame) return;
      frame = el('iframe', 'hero-live');
      frame.src = 'demos/sandbox/index.html?embed&bg=%23F3F4F6&v=20261203e';
      frame.title = 'The 3D simulator, running live';
      frame.addEventListener('load', function () { loaded = true; run(); });   /* messages sent before this were lost: send sleep or wake now */
      $('.scene-3d', stage).appendChild(frame);
    }
    /* two ways in, one loader. Quiet: the live simulator shows in the stage and the HUD counts, but the page stays in
       its watching state ("Take control" still there, controls still hidden). Full: quiet, plus the controls. */
    function goQuiet() {
      if (mode === 'live') return;
      mode = 'live';
      stage.classList.add('is-live', 'is-quiet');      /* quiet: watch only, the simulator takes no clicks (no cutting) */
      liveOnly.forEach(function (d) { d.hidden = false; });
      paint(); run();
    }
    function goLive() {
      goQuiet();
      stage.classList.remove('is-quiet');               /* clicking and cutting come with "Take control" */
      go.hidden = true; liveBox.hidden = false;
    }
    function whenLoaded(fn) {                       /* the frame, loaded now or when it finishes; never a second load */
      if (!frame) load();
      if (loaded) fn(); else frame.addEventListener('load', function () { setTimeout(fn, 400); }, { once: true });
    }
    window.addEventListener('message', function (e) {
      const m = e.data;
      if (!m || m.mb !== 'sandbox' || !frame || e.source !== frame.contentWindow) return;
      if (m.state === 'wheel') return wheelFromFrame(m.dy);
      if (m.state === 'touched') return takeOver();
      if (m.state === 'failed') { mode = 'failed'; go.hidden = true; return; }
      if (m.state === 'ready') run();            /* a sleep sent before it had loaded was lost: tell it again */
      if (!ready) { ready = true; sendWord(); }  /* it's running: a word typed while it loaded can go now */
      if (mode !== 'live') return;
      last3d = m;
      if (scene !== '3d') return;
      paint();
      $('#hud-fill').textContent = m.fill;
      $('#hud-attached').textContent = m.attached;
      $$('[data-shape]').forEach(function (b) { b.setAttribute('aria-pressed', String(b.dataset.shape === m.shape)); });
      $$('[data-brain]').forEach(function (b) { b.setAttribute('aria-pressed', String(b.dataset.brain === m.brain)); });
      $$('[data-look]').forEach(function (b) { b.setAttribute('aria-pressed', String(b.dataset.look === m.look)); });
    });

    function takeControl() {                      /* the full controls; reuses a simulator already loaded quietly */
      takeOver();
      if (scene !== '3d') show('3d');
      whenLoaded(goLive);
    }
    function quietLive() {                        /* a word from the hero box: build it in 3D, controls stay away */
      takeOver();                                 /* stops the 3D/2D switching */
      if (scene !== '3d') show('3d');
      whenLoaded(goQuiet);
    }
    go.addEventListener('click', takeControl);

    /* a word to build, from the box under the claim or the one in the live controls. The simulator draws it in
       Arial Black, upper case, at most 10 characters: keep to letters, digits and a few signs that read as bots */
    const heroWord = $('#hero-word-in'), liveWord = $('#word');
    function stripWord(s) { return String(s || '').normalize('NFD').replace(/[^A-Za-z0-9 !?&+#-]/g, ''); }   /* é -> e: the accent splits off and goes */
    function cleanWord(s) { return stripWord(s).toUpperCase().replace(/\s+/g, ' ').slice(0, 10); }
    function sendWord() {
      if (!wordQueued || !ready) return;
      send('text', wordQueued); wordQueued = '';
    }
    function buildWord(raw) {
      const w = cleanWord(raw).trim();
      if (!w) return;
      heroWord.value = w; liveWord.value = w;      /* the two boxes say the same thing */
      wordNow = w; wordQueued = w;
      if (liveBox.hidden) quietLive(); else takeControl();   /* controls closed: watch it quietly. open: as before */
      sendWord();                                /* or waits for the frame to say it's running */
    }
    [heroWord, liveWord].forEach(function (input) {   /* drop what it can't build as it's typed (CSS shows it upper case) */
      const strip = function (e) {
        if (e.isComposing) return;                   /* a phone keyboard mid-word: wait for compositionend */
        const v = stripWord(input.value);
        if (v === input.value) return;
        const at = Math.max(0, input.selectionStart - (input.value.length - v.length));
        input.value = v; input.setSelectionRange(at, at);
      };
      input.addEventListener('input', strip);
      input.addEventListener('compositionend', strip);
    });
    $('#hero-word').addEventListener('submit', function (e) {
      e.preventDefault();
      buildWord(heroWord.value);
      if (window.matchMedia('(pointer: coarse)').matches) heroWord.blur();   /* put the phone keyboard away */
    });
    function drive(sel, key, cmd) {
      $$(sel).forEach(function (b) { b.addEventListener('click', function () { takeOver(); send(cmd, b.dataset[key]); }); });
    }
    drive('[data-shape]', 'shape', 'shape'); drive('[data-brain]', 'brain', 'brain'); drive('[data-look]', 'look', 'look');
    $('#knock').addEventListener('click', function () { takeOver(); send('cut'); });
    $('#word-form').addEventListener('submit', function (e) { e.preventDefault(); buildWord(liveWord.value); });

    /* the clip is a recording of this same simulator. The live one only loads when someone asks for it ("Take control"):
       loading it in the background to test the machine cost seconds of the page's main thread just as people start scrolling */
    paint(); run(); schedule();
  }

  /* ================================================================ lizard */
  function wireLizard() {
    const stage = $('#heal-stage'), clip = $('#heal-clip'), go = $('#liz-go');
    if (!stage) return;
    const liveOnly = $$('.live-only', $('#heal'));
    let frame = null, visible = false, ready = false, queue = [];
    const send = function (cmd) { if (frame && frame.contentWindow) frame.contentWindow.postMessage({ mb: 'cmd', cmd: cmd }, '*'); };
    function playClip(on) {
      if (!clip) return;
      if (on && !reduced) { const p = clip.play(); if (p && p.catch) p.catch(function () {}); } else clip.pause();
    }
    /* the clip stands in until someone asks for the live swarm: no frame is loaded before that */
    function goLive() {
      if (frame) return;
      frame = el('iframe'); frame.src = stage.dataset.src; frame.title = 'The lizard: a live particle swarm';
      stage.appendChild(frame);
      go.hidden = true;
    }
    function live() {                                /* the frame has reported ready: fade across */
      ready = true;
      stage.classList.add('is-live');
      liveOnly.forEach(function (d) { d.hidden = false; });
      playClip(false);
      send(visible ? 'wake' : 'sleep');
      queue.forEach(send); queue = [];
    }
    onScreen(stage, function (v) {
      visible = v;
      if (ready) send(v ? 'wake' : 'sleep'); else playClip(v);
    });
    go.addEventListener('click', goLive);
    stage.addEventListener('click', goLive);
    $$('[data-lizard]').forEach(function (b) {
      b.addEventListener('click', function () {
        if (ready) return send(b.dataset.lizard);
        queue.push(b.dataset.lizard); goLive();
      });
    });
    window.addEventListener('message', function (e) {
      const m = e.data;
      if (!m || m.mb !== 'lizard' || !frame || e.source !== frame.contentWindow) return;
      if (m.state === 'wheel') return wheelFromFrame(m.dy);
      if (m.state === 'ready' && !ready) live();
      if (m.particles && m.particles !== '-') $('#liz-n').textContent = m.particles;
      if (m.match && m.match !== '-') $('#liz-match').textContent = m.match;
      if (m.step !== undefined) $('#liz-step').textContent = m.step;
    });
  }

  /* ================================================================ plates */
  function plate(m) {
    const fig = el('figure', 'plate' + (m.swarm || m.transport !== undefined ? ' plate-live' : ''));
    const frame = el('div', 'plate-frame' + (m.blend ? ' is-blend' : ''));
    frame.style.setProperty('--ratio', m.crop || m.ratio || (m.w && m.h ? m.w + '/' + m.h : '16/9'));
    if (m.video) {
      const v = el('video'); v.disablePictureInPicture = true; v.setAttribute('disablepictureinpicture', '');
      v.muted = true; v.loop = true; v.playsInline = true; v.preload = 'none';
      v.setAttribute('muted', ''); v.setAttribute('playsinline', '');
      v.poster = 'media/' + m.video + '.jpg';
      v.setAttribute('aria-label', m.alt || '');
      v.dataset.autoplay = '';
      const s = el('source'); s.src = 'media/' + m.video + '.mp4'; s.type = 'video/mp4';
      v.appendChild(s); frame.appendChild(v);
    } else if (m.img) {
      const i = el('img');
      i.src = 'media/' + m.img; i.alt = m.alt || ''; i.loading = 'lazy'; i.decoding = 'async';
      if (m.w) { i.width = m.w; i.height = m.h; }
      if (m.pos) i.style.objectPosition = m.pos;
      frame.appendChild(i);
    } else if (m.swarm) {
      const c = el('canvas');
      c.setAttribute('role', 'img'); c.setAttribute('aria-label', m.alt || '');
      c.dataset.swarm = m.swarm;
      frame.appendChild(c);
    } else if (m.transport !== undefined) {
      const c = el('canvas');
      c.setAttribute('role', 'img'); c.dataset.transport = String(m.transport);
      frame.appendChild(c);
    }
    fig.appendChild(frame);
    if (m.caption) fig.appendChild(el('figcaption', '', m.caption));
    return fig;
  }
  function aside(label, text, snag) {
    const a = el('aside', 'aside' + (snag ? ' is-snag' : ''));
    a.appendChild(el('p', 'aside-label', label));
    a.appendChild(el('p', '', text));
    return a;
  }

  /* ============================================================== notebook */
  const STATE = { stopped: 'Stopped', open: 'Still open' };
  function entry(e) {
    const state = e.state || 'done';
    const art = el('article', 'entry is-' + state + (e.media ? ' has-media' : ''));
    const head = el('header', 'entry-head');
    const mark = el('span', 'mark' + (state === 'done' ? '' : ' is-' + state)); mark.setAttribute('aria-hidden', 'true');
    head.appendChild(mark);
    head.appendChild(el('h3', 'entry-title', e.title));
    if (STATE[state]) head.appendChild(el('p', 'entry-state', STATE[state]));
    art.appendChild(head);
    if (e.media) art.appendChild(plate(e.media));
    art.appendChild(el('p', 'entry-body', e.body));
    if (e.stats && e.stats.length) {
      const dl = el('dl', 'stats');
      e.stats.forEach(function (s) {
        const d = el('div', 'stat');
        d.appendChild(el('dt', '', s[1])); d.appendChild(el('dd', '', s[0]));
        dl.appendChild(d);
      });
      art.appendChild(dl);
    }
    if (e.note) art.appendChild(aside(e.note.label, e.note.text, false));
    if (e.snag) art.appendChild(aside('What went wrong', e.snag, true));
    if (e.links && e.links.length) {
      const p = el('p', 'entry-links');
      e.links.forEach(function (l) { const a = el('a', '', l[0]); a.href = l[1]; p.appendChild(a); });
      art.appendChild(p);
    }
    return art;
  }
  function renderNotebook() {
    const host = $('#days');
    if (!host || !MB) return;
    host.textContent = '';
    MB.days.forEach(function (d) {
      const sec = el('section', 'day' + (d.entries.length === 1 ? ' is-solo' : ''));
      sec.setAttribute('aria-label', d.day ? d.month + ' ' + d.day : d.month);
      const date = el('div', 'day-date');
      if (d.day) { date.appendChild(el('p', 'day-month', d.month)); date.appendChild(el('p', 'day-num units', d.day)); }
      else date.appendChild(el('p', 'day-num units is-word', d.month));
      sec.appendChild(date);
      const list = el('div', 'day-entries');
      d.entries.forEach(function (e) { list.appendChild(entry(e)); });
      sec.appendChild(list);
      host.appendChild(sec);
    });
  }

  /* ========================================================== reading list */
  function renderResearch() {
    const host = $('#reading');
    if (!host || !MB) return;
    MB.research.forEach(function (g) {
      const sec = el('section', 'group'); sec.id = 'rs-' + g.id;
      const head = el('div', 'group-head');
      if (g.pic) head.appendChild(plate(g.pic));
      head.appendChild(el('h3', '', g.title));
      head.appendChild(el('p', '', g.lede));
      sec.appendChild(head);
      const list = el('ul', 'papers');
      g.items.forEach(function (p) {
        const li = el('li', 'paper');
        const t = el('p', 'paper-title'); const a = el('a', '', p.t); a.href = p.u; t.appendChild(a);
        li.appendChild(t);
        li.appendChild(el('p', 'paper-by', p.a + '. ' + p.v + '.'));
        li.appendChild(el('p', 'paper-what', p.d));
        li.appendChild(el('p', 'paper-use', p.use));
        list.appendChild(li);
      });
      sec.appendChild(list);
      host.appendChild(sec);
    });
    const w = $('#watch');
    if (w) MB.watch.forEach(function (x) {
      const li = el('li'); const a = el('a', '', x[0]); a.href = x[2];
      li.appendChild(a); li.appendChild(el('span', '', x[1]));
      w.appendChild(li);
    });
  }

  /* ============================================ clips, playback, animation */
  function toggleButton(frame, isPaused, onToggle) {
    const b = el('button', 'plate-toggle'); b.type = 'button';
    const set = function (p) { b.textContent = p ? 'Play' : 'Pause'; frame.classList.toggle('is-paused', p); };
    set(isPaused());
    b.addEventListener('click', function () { onToggle(); set(isPaused()); });
    frame.appendChild(b);
    return set;
  }
  function wireVideos() {
    const vids = $$('video[data-autoplay]');
    vids.forEach(function (v) {
      v.userPaused = reduced;
      const set = toggleButton(v.parentNode, function () { return v.paused; }, function () {
        if (v.paused) { v.userPaused = false; v.play().catch(function () {}); } else { v.userPaused = true; v.pause(); }
      });
      v.addEventListener('play', function () { set(false); });
      v.addEventListener('pause', function () { set(true); });
    });
    if (!('IntersectionObserver' in window)) return;
    const io = new IntersectionObserver(function (es) {
      es.forEach(function (e) {
        const v = e.target;
        if (e.isIntersecting && e.intersectionRatio >= 0.35) { if (!v.userPaused) v.play().catch(function () {}); }
        else if (!v.paused) v.pause();
      });
    }, { threshold: [0, 0.35, 0.7] });
    vids.forEach(function (v) { io.observe(v); });
  }

  const ON_PAPER = { dot: '#15171B', ghost: '#E4E7EC', accent: '#F26A1B' };
  function mountSwarm(canvas, mode, opt, label) {
    if (!window.MBSwarm || !canvas) return;
    const p = window.MBSwarm.mount(canvas, mode, opt);
    if (!reduced) toggleButton(canvas.parentNode, function () { return p.paused; }, function () { p.setPaused(!p.paused); });
  }
  function wireSwarms() {
    mountSwarm($('#flow-wall'), 'wall', Object.assign({}, ON_PAPER));
    mountSwarm($('#flow-repair'), 'repair', Object.assign({}, ON_PAPER));
    $$('canvas[data-swarm]').forEach(function (c) { mountSwarm(c, c.dataset.swarm, Object.assign({}, ON_PAPER)); });
    mountSwarm($('#pucks'), 'pucks', { dot: '#1B1D22', lid: '#F3F4F6', accent: '#F26A1B', ghost: '#E4E7EC' });
  }

  /* the carrying story: the animation stays beside you while the steps scroll past. A step takes over when its top
     passes a line a little below the top of the animation (on a phone, just under it, since the text runs beneath) */
  function wireStory() {
    const story = $('#story'), c = $('#transport');
    if (!story || !c || !window.MBTransport) return;
    const steps = $$('.story-step', story), stage = $('.story-stage', story);
    const p = window.MBTransport.mount(c, { scene: 0 });
    if (!reduced) toggleButton(c.parentNode, function () { return p.paused; }, function () { p.setPaused(!p.paused); });
    /* while choosing how the paragraphs are set: ?text=a, b or c (see css). Same words in all three */
    const look = (new URLSearchParams(location.search).get('text') || '').toLowerCase();
    if (/^[abc]$/.test(look)) {
      story.classList.add('text-' + look);
      const KEY = ['goes round a corner without rotating', 'losing one changes little', 'A bigger box needs more bots, not a bigger robot.',
                   'Here the outline is whatever needs moving.', 'The load doesn’t wait for a battery.'];
      steps.forEach(function (st, k) {
        const para = $('p', st); if (!para) return;
        const t = para.textContent;
        if (look === 'b') {
          const cut = t.search(/[.?!]\s/) + 1;
          if (cut > 0) { para.textContent = ''; const lead = el('span', 'lead'); lead.textContent = t.slice(0, cut); para.appendChild(lead); para.appendChild(document.createTextNode(t.slice(cut).trim())); }
        } else if (look === 'c' && KEY[k] && t.indexOf(KEY[k]) >= 0) {
          const i = t.indexOf(KEY[k]), m = el('mark'); m.textContent = KEY[k];
          para.textContent = t.slice(0, i); para.appendChild(m); para.appendChild(document.createTextNode(t.slice(i + KEY[k].length)));
        }
      });
    }
    const narrow = window.matchMedia('(max-width: 899px)');
    const tocList = $('.story-toc', story), toc = tocList ? $$('li', tocList) : [];
    if (tocList) tocList.classList.add('is-live');
    toc.forEach(function (li, k) {                 /* an icon takes you to its step, lined up with the animation */
      li.firstElementChild.addEventListener('click', function () {
        /* where the step should end up: level with the animation once it has pinned (it may not have yet) */
        const stuck = parseFloat(getComputedStyle(stage).top) || 0, target = narrow.matches ? stuck + stage.offsetHeight + 24 : stuck;
        const y = window.scrollY + steps[k].getBoundingClientRect().top - target + 2;
        window.scrollTo({ top: y, behavior: reduced ? 'auto' : 'smooth' });
      });
    });
    let now = -1, queued = false;
    /* the text follows the scroll rather than snapping: a step brightens as it rises towards the line, and the one
       before fades as the new one takes over */
    const DIM = 0.22, lerp = function (a, b, u) { return a + (b - a) * Math.min(1, Math.max(0, u)); };
    function update() {
      queued = false;
      const r = stage.getBoundingClientRect(), line = narrow.matches ? r.bottom + 24 : r.top + r.height * 0.3, vh = window.innerHeight;
      const d = steps.map(function (s) { return (s.getBoundingClientRect().top - line) / vh; });   /* > 0: still below the line */
      let i = 0;
      d.forEach(function (x, k) { if (x <= 0) i = k; });
      steps.forEach(function (s, k) {
        let o;
        if (k > i) o = lerp(1, DIM, d[k] / 0.4);                        /* coming up */
        else if (k === i) o = 1;
        else o = lerp(1, DIM, -d[k + 1] / 0.18);                        /* handing over to the next */
        s.style.opacity = o.toFixed(3);
      });
      if (i === now) return;
      now = i;
      steps.forEach(function (s, k) { s.classList.toggle('is-now', k === i); });
      p.setScene(+steps[i].dataset.scene);
      /* the icons: every benefit named so far is in, the current one outlined */
      toc.forEach(function (li, k) {
        li.classList.toggle('is-seen', k <= i); li.classList.toggle('is-now', k === i);
        const b = li.firstElementChild; if (k === i) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
      });
    }
    function queue() { if (!queued) { queued = true; requestAnimationFrame(update); } }
    window.addEventListener('scroll', queue, { passive: true });
    window.addEventListener('resize', queue);
    update();

    $$('canvas[data-transport]').forEach(function (m) {         /* small copies, used as pictures elsewhere */
      window.MBTransport.mount(m, { scene: +m.dataset.transport, labels: false });
    });
  }

  /* the bar's links follow your reading: the section you're in gets a line that fills as you go through it.
     A link's section runs from its target to the next link's target (Simulators covers the lizard and the 2D swarm). */
  (function () {
    const links = $$('.bar-nav a[href^="#"]').map(function (a) { return { a: a, t: $(a.getAttribute('href')) }; }).filter(function (l) { return l.t; });
    if (!links.length) return;
    links.forEach(function (l) { l.a.dataset.spy = ''; });
    /* measure where the sections are only when the page changes size; scrolling is then just arithmetic, no layout */
    let queued = false, stale = true, end = 0;
    function measure() {
      end = document.documentElement.scrollHeight;
      links.forEach(function (l) { l.top = l.t.getBoundingClientRect().top + window.scrollY; });
      stale = false;
    }
    function update() {
      queued = false;
      if (stale) measure();
      const y = window.scrollY + window.innerHeight * 0.35;
      links.forEach(function (l, i) {
        const top = l.top, next = links[i + 1] ? links[i + 1].top : end;
        const lastStop = links[i + 1] ? next : end - window.innerHeight * 0.65;   /* the last one fills when the page bottoms out */
        const on = y >= top && y < next;
        const read = on ? Math.min(1, Math.max(0, (y - top) / Math.max(1, lastStop - top))).toFixed(3) : '0';
        if (on !== l.on) { l.on = on; if (on) l.a.setAttribute('aria-current', 'true'); else l.a.removeAttribute('aria-current'); }
        if (read !== l.read) { l.read = read; l.a.style.setProperty('--read', read); }
      });
    }
    function queue() { if (!queued) { queued = true; requestAnimationFrame(update); } }
    function remeasure() { stale = true; queue(); }
    window.addEventListener('scroll', queue, { passive: true });
    window.addEventListener('resize', remeasure);
    if ('ResizeObserver' in window) new ResizeObserver(remeasure).observe(document.body);   /* images and demos loading in move things */
    update();
  })();

  /* the bar's wordmark stays hidden while the big one in the hero is on screen */
  (function () {
    const bar = $('.bar'), mark = $('#wordmark');
    if (!bar || !mark) return;
    onScreen(mark, function (v) { bar.classList.toggle('at-top', v); }, '-52px 0px 0px 0px');
  })();

  if (window.MBFooter && $('#foot-bots')) window.MBFooter.mount($('#foot-bots'));
  (function () {                                   /* the hero's wordmark: the same bots, dark on paper */
    const h1 = $('#wordmark');
    if (!window.MBFooter || !h1) return;
    /* swap the text for bots only once the font is in: the bots take their size from the text's box,
       and laying them out on the fallback font first made them jump */
    const swap = function () {
      const c = el('canvas', 'word-bots'); c.setAttribute('aria-hidden', 'true');
      h1.appendChild(c); h1.classList.add('has-bots');
      window.MBFooter.mount(c, { fit: h1, rest: '#15171B' });
    };
    if (document.fonts && document.fonts.load) document.fonts.load('350 100px Handjet').then(swap, swap); else swap();
  })();

  renderNotebook();
  renderResearch();
  wireHero();
  wireLizard();
  wireVideos();
  wireSwarms();
  wireStory();
})();
