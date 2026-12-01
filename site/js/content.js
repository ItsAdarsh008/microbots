/* Every word in the lab notebook and the reading list lives in this file.

   The notebook is a list of days. To add a milestone, add an entry to a day (or add a day).
     title, body (body may contain simple HTML)
     state   'done' (default) | 'stopped' | 'open'
     stats   [[number, label], ...]            optional, up to three
     media   { video: 'name' }                 site/media/name.mp4 + name.jpg poster
             { img: 'file.png', w, h }         site/media/file.png
             { swarm: 'repair' | 'wall' }      live playback of data/swarm-more.js
             { transport: 0 }                  a small copy of the carrying animation (scene number)
             plus alt, caption, ratio ('4/3'), crop ('944/420') and pos ('50% 40%') to trim an image,
             blend (true lets a white figure take the page colour)
     note    { label, text }                   optional aside
     snag    what went wrong, in one or two sentences
     links   [[label, url], ...]

   The page is about the product, so entries don't name who did what.
   Numbers come from the journals and experiment logs in the repo. If you change one, change it there too. */

window.MB = (function () {
  'use strict';

  const GH = 'https://github.com/ItsAdarsh008/microbots';
  const file = (branch, path) => GH + '/blob/' + branch + '/' + path;
  const dir = (branch, path) => GH + '/tree/' + branch + '/' + path;
  const NPA = 'phase3-npa-particle-nca', FLOW = 'diffusion-swarm', EMG = 'emergent-physics';

  const days = [
    {
      month: 'Oct', day: '22',
      entries: [
        {
          title: 'Dots, wandering',
          body: 'A thousand dots taking random steps. Nothing smart yet. This is the physics every later bot stands on, written twice: once in NumPy, once in JAX so it can run on a GPU.',
          stats: [['1,000', 'dots'], ['8/8', 'checks pass']],
          media: { video: 'p0-random-walk', ratio: '1/1', alt: 'A cloud of dots spreading out as each one takes random steps.' },
          links: [['Code', dir('main', 'phase0')], ['Chapter 0', file('main', 'textbook/00-random-walk.md')]],
        },
        {
          title: 'A flock with no leader',
          body: 'A thousand bots that only look at their neighbours: stay close, don’t collide, face the same way. The group moves as one anyway. Halfway through, a beacon switches on and the flock turns toward it.',
          stats: [['1,000', 'bots'], ['3', 'local rules'], ['10/10', 'checks pass']],
          media: { video: 'p1-flock', ratio: '1/1', alt: 'A thousand coloured dots moving together as a flock toward a beacon.' },
          links: [['Code', dir('main', 'phase1')], ['Chapter 1', file('main', 'textbook/01-flocking.md')]],
        },
      ],
    },
    {
      month: 'Oct', day: '23',
      entries: [
        {
          title: '150 robots build a K',
          body: 'A rebuild of Harvard’s 2014 Kilobot experiment. Each robot carries a map of the shape, senses how far away its neighbours are, and follows a few rules. They crawl round the edge of the group and stop where the shape needs them.',
          stats: [['150', 'robots'], ['12/12', 'checks pass']],
          media: { video: 'p2-kilobot-k', ratio: '1/1', alt: 'Purple dots filling in the letter K while orange dots crawl around its edge.' },
          links: [['Code', dir('main', 'phase2')], ['Chapter 2', file('main', 'textbook/02-self-assembly.md')], ['The 2014 paper', 'https://doi.org/10.1126/science.1254295']],
        },
        {
          title: 'Microbot v1, a real bot to aim for',
          body: 'The first hardware design, modelled in CadQuery: a 30 mm ball with an arm on each pole. Each arm has three joints, and all six connectors are identical, so an arm tip of one bot docks into the side of the next. Bots link into triangles, squares, hexagons and a 2×2×2 block.',
          stats: [['30 mm', 'ball'], ['81 mm', 'tip to tip'], ['19.3 g', 'estimated']],
          media: { img: 'overview.png', w: 2250, h: 900, blend: true, alt: 'Renders of microbot v1: a black ball with two copper-hinged arms, in four poses, then linked into a triangle, square, hexagon, zigzag, block and T-junction.' },
          snag: 'Motors, gears and the circuit board aren’t modelled yet. The 3 N connector hold is an assumption, not a measurement.',
          links: [['Design note', file('main', 'assets/microbot_v1/DESIGN.md')]],
        },
      ],
    },
    {
      month: 'Oct', day: '24',
      entries: [
        {
          title: 'A swarm that grows into a lizard',
          body: 'A rebuild of Neural Particle Automata from the paper’s equations. Every dot runs the same tiny network and senses only the dots near it. Together they grow into a lizard, and pull themselves back together after damage. Training on cuts, tears and clumps lifted repair of hard damage from about 0.55 to 0.98, where 1 is fully repaired.',
          stats: [['1,024', 'particles'], ['19,328', 'weights in each'], ['404', 'training runs']],
          media: { video: 'k-lizard-repair', ratio: '604/200', alt: 'Three green lizards made of dots, each re-forming after its head is wiped, its tail cut off or a foot torn away.', caption: 'Head wiped, tail cut off, foot torn away. The best model, 440 steps later.' },
          snag: '“Repaired” means the survivors re-form the lizard at lower density. Missing dots don’t come back.',
          links: [['Try it', '#heal'], ['Code', dir(NPA, 'phase3/npa')], ['Journal', file(NPA, 'phase3/npa/lab/FINDINGS.md')]],
        },
        {
          title: 'The CAD bot meets physics',
          body: 'The CAD meshes, dropped into MuJoCo. The gait everyone assumed, pivoting on an arm tip, fails because the tip slips. What works is rolling by reaction along a single line, about 0.3 mm per degree of arm swing, plus a quarter turn that takes four seconds.',
          stats: [['0.3 mm', 'per degree of swing'], ['4.1 s', 'per quarter turn'], ['100%', 'of test turns stay upright']],
          media: { video: 'k-mujoco-6bots', ratio: '4/3', alt: 'Six microbots with two arms each rolling across a checkered floor in a physics simulator.', caption: 'Six CAD microbots rolling in MuJoCo. Movement only: nothing here reacts to its neighbours.' },
          snag: 'From the findings: “The CAD cannot move on a flat surface as designed: no wheels or feet.” Chaining gaits together isn’t solved either.',
          links: [['Findings', file(NPA, 'assets/microbot_v1/mujoco/FINDINGS.md')]],
        },
      ],
    },
    {
      month: 'Oct', day: '25',
      entries: [
        {
          title: 'Would it survive a real body?', state: 'stopped',
          body: 'What if each dot were a microbot v1? That means about 7 visible neighbours, no compass, and motion along a single line. Repair suffered, and the cause turned out to be how far a bot can sense, not how it moves. A second sensing ring won part of it back. Then the campaign stopped: every result used about a thousand bots, and nothing had been run at the 3 to 10 bodies a first hardware build would have.',
          stats: [['404', 'runs archived'], ['19', 'weight files'], ['7', 'neighbours a real bot sees']],
          media: { video: 'k-lizard-body', ratio: '1/1', alt: 'Four lizards made of 1,024 bots: undamaged, with a piece cut off, squashed, and scrambled, each repairing.', caption: '1,024 bots under the body model: no damage, a piece cut off, squashed, scrambled.' },
          note: { label: 'From the release notes', text: '“Treat this as an archive of what was tried, not as a method that works for small robot groups.”' },
          links: [['The release', dir(NPA, 'phase3/npa/release')], ['Embodiment notes', file(NPA, 'phase3/npa/lab/embodiment.md')]],
        },
        {
          title: 'Cube bots that never let go',
          body: 'Real programmable matter has to hold itself up, so every bot stays linked while the swarm reshapes. A cube bot can slide along a surface or roll over an edge, and a move is only allowed if no bot loses its chain of links to the floor. Cut the top out of an arch and the spares climb back up and rebuild it.',
          stats: [['2', 'moves: slide and pivot'], ['174', 'bots in the first arch'], ['17/17', 'checks pass']],
          media: { img: 'l1-moves.png', w: 838, h: 345, blend: true, alt: 'Two diagrams. Slide: an orange cube glides one cell along a row of purple cubes. Pivot: an orange cube rolls over the edge of the cube beneath it, around a hinge at the corner.', caption: 'The only two moves. A pivot swings through the corner cell, so that cell has to be empty.' },
          links: [['Code', dir('main', 'linking')], ['Chapter L1', file('main', 'textbook/L1-linking.md')]],
        },
      ],
    },
    {
      month: 'Oct', day: '26',
      entries: [
        {
          title: 'In the browser, at a thousand bots',
          body: 'The same rules, ported to a 3D page anyone can open: the simulator at the top of this page. Thirteen shapes, from a 430-bot bridge to a 902-bot arch and a hollow 832-bot dome. Type a word and the swarm builds it as 3D letters. Harder shapes needed new behaviour: splitting the swarm between build sites, claiming holes, and keeping out of spaces the shape is about to seal.',
          stats: [['902', 'bots in the big arch'], ['13', 'shapes'], ['4 to 23 ms', 'per step']],
          media: { video: 'l-dome-build', ratio: '640/462', blend: true, alt: 'Hundreds of cubes stacking into a hollow dome while spares queue on a parking pad.', caption: 'A hollow dome going up: 832 bots.' },
          snag: 'Bots crawled inside the dome to help, and the dome closed over them. Keep-out zones fixed it.',
          links: [['Run it', '#build'], ['What was tried', file('main', 'linking/EXPERIMENTS.md')]],
        },
      ],
    },
    {
      month: 'Oct', day: '27',
      entries: [
        {
          title: 'The real bot’s rules',
          body: '“Real render” draws every bot as microbot v1 and switches to its linking rules: a link is an arm tip plugged into a neighbour’s side port, and bots that merely touch aren’t attached. Turn on real connector strength and only one bot may stick out sideways, so the swarm plans support pillars and builds them first.',
          stats: [['245', 'support bots under the long bridge'], ['1', 'bot may overhang']],
          media: { img: 'real_bridge_pillars.png', w: 944, h: 800, crop: '944/420', pos: '50% 50%', blend: true, alt: 'A long bridge made of ball-and-arm microbots, with blue support pillars under the deck.', caption: 'The long bridge under real connector strength. Blue bots are support pillars.' },
          note: { label: 'Nobody programmed this', text: 'Before the planner existed, spares sometimes piled up under the deck and held it up like scaffolding. The planner now does on purpose what the swarm stumbled into.' },
          snag: 'With arm links and the strength limit together, the arch still jams in 7 of 8 runs, stuck between 95% and 99.7% built.',
          links: [['Experiment log', file('main', 'linking/EXPERIMENTS.md')]],
        },
        {
          title: 'From rules to a trained model',
          body: 'One small network, copied into every bot. Each bot feeds it only what it can see in the 5×5×5 block around itself, and it picks one of 19 moves. It learned by copying the rules, then by driving the swarm itself and being corrected. It builds shapes it never trained on, up to about 900 bots.',
          stats: [['52,627', 'weights'], ['19', 'moves to choose from'], ['16/16', 'builds of shapes it never saw']],
          media: { img: 'trained_model_pyramid.png', w: 1280, h: 800, blend: true, alt: 'The browser sandbox mid-build: the trained model steering 770 cube bots into a pyramid.', caption: 'The trained model, not the rules, building a 770-bot pyramid.' },
          snag: 'First try in the browser: 0 of 9 builds. Every training build had sat in the same spot, so the network had quietly learned “drift this way”. A four-number compass fixed it.',
          links: [['Code', dir('main', 'linking/learn')], ['Chapter L2', file('main', 'textbook/L2-from-rules-to-a-model.md')]],
        },
      ],
    },
    {
      month: 'Oct', day: '28',
      entries: [
        {
          title: 'Every decision made locally',
          body: 'No global layer plan and no global “will anything fall?” check. Each shape cell decides for itself when it is ready to be filled. Each bot remembers which neighbour holds it up, and only moves once the bots it holds have somewhere else to hang. A broken bot notices its own falls and takes itself to a reject pad.',
          stats: [['902', 'bots, built and repaired'], ['0', 'bots dropped in any test'], ['2', 'falls before a bot retires']],
          media: { video: 'l-arch-902', ratio: '964/302', blend: true, alt: 'The same 902-bot arch drawn twice, as ball-and-arm microbots and as cubes, being built, cut and repaired.', caption: 'One run, drawn twice: as microbot v1 on the left, as cubes on the right.' },
          snag: 'Still global: the support planner, and the map the rules crawl along. A broken bot that only falls once is never caught.',
          links: [['The full story so far', file('main', 'progress.md')]],
        },
      ],
    },
    {
      month: 'Oct', day: '29',
      entries: [
        {
          title: 'A swarm that flows into shape',
          body: 'A new approach: flow matching, the maths behind image generators, pointed at bots. 256 bots start as a pile. One shared network tells each bot which way to move, using its neighbours’ positions, a shared clock and a coarse map of the target. 215 trainings in about two days, on five rented A100s.',
          stats: [['256', 'bots per swarm'], ['215', 'training runs'], ['25 min', 'per run, about']],
          snag: 'At 11:36 that night the demo was opened for the first time, and the shapes were fuzzy blobs where a simple hand-written rule drew crisp ones. Every “beats the baseline” claim was withdrawn. The score was replaced with one that matches what you see: how well the swarm’s footprint overlaps the target.',
          links: [['See it', '#flow'], ['Code', dir(FLOW, 'diffusion')], ['Overview', file(FLOW, 'diffusion/README.md')]],
        },
        {
          title: 'Three and five times the bots',
          body: 'Up to about 5,200 cube bots in the browser. Only the nearest bots get to work, four per open cell, so the rest stay parked instead of crowding in. The long bridge now builds in about 130 steps instead of 200.',
          stats: [['5,200', 'bots, about'], ['130', 'steps for the long bridge'], ['15 to 25 ms', 'per step']],
          snag: 'Letting spares leave a heap from the top wasn’t measurably faster, and 3× builds leave 22 to 63 spares perched on the structure.',
        },
      ],
    },
    {
      month: 'Oct', day: '30',
      entries: [
        {
          title: 'Three fixes, and it holds',
          body: 'Penalise finishing outside the shape. Train with a noisy clock. Start some training runs from a damaged shape, because repair doesn’t come for free. The final swarm senses only as far as a v1 arm can reach, about 2.3 bot spacings. On one common test of never-trained shapes, scored on Nov 2, it reaches 0.75, where the hand-written rule gets 0.58 and the ceiling for this many bots is 0.82.',
          stats: [['0.75', 'overlap with the target'], ['0.97', 'of a cut refilled'], ['103/204', 'runs beat the rule']],
          snag: 'The hand-written rule still draws crisper outlines, and thin parts only partly refill. It also formed shapes with 2,048 bots without retraining, but that is one model and one seed.',
          links: [['See it', '#flow']],
        },
      ],
    },
    {
      month: 'Nov', day: '4',
      entries: [
        {
          title: 'A network with neighbours and a memory',
          body: 'The first 3D model saw a fixed block of cells. This one talks: touching bots pass messages three times a step, and a GRU gives each bot a memory. It trained on a free Colab T4. In the hard run, with three times the bots, it finished 9 of 9 builds, including a tower it never trained on, 5 to 15% slower than the rules it copies.',
          stats: [['109,844', 'weights'], ['3', 'message rounds per step'], ['9/9', 'builds at 3× bots']],
          snag: 'The first run, on a CPU, failed outright: the wall stalled at 12 of 81 cells. The trained model then woke nearly every spare, 321 of 324, where the rules wake 113. A 50% cut-off fixes that, but it is fragile. At 65%, nothing gets built.',
          links: [['Code', file('main', 'linking/learn/gnn_gru.py')], ['Colab runs', dir('main', 'notebooks/runs')]],
        },
        {
          title: 'Let physics teach it. It fell over.', state: 'stopped',
          body: 'A new question: stop hand-writing structural rules. Give 128 disc bots gravity, friction and bonds that can snap, and train for a shape that stays standing. Across seven waves and about 60 runs, the swarm never stood better than bots simply placed in the target and frozen. By the plan’s own test, the idea was falsified.',
          stats: [['128', 'disc bots'], ['60', 'runs, about'], ['70 to 90%', 'of bots fell']],
          media: { img: 'k-emergent-collapse.png', w: 972, h: 471, blend: true, alt: 'Two panels. Left: dots loosely filling an arch shape. Right: the same dots slumped into a heap on the floor.', caption: 'Built an arch (left). Let go (right).' },
          links: [['The plan', file(EMG, 'emergent/PLAN.md')], ['Journal', file(EMG, 'emergent/JOURNAL.md')]],
        },
      ],
    },
    {
      month: 'Nov', day: '5',
      entries: [
        {
          title: 'On a lattice, scaffolding appears',
          body: 'Same question, moved onto a side-view grid with the cube bots’ slide and pivot moves and one physical rule: only one bot may stick out sideways. A small controller, trained by evolution on a single number: how much of the target ends up filled. Bots outside the target began propping up the overhangs, with colonnades under bridge decks and pillars under mushroom caps. Nothing asked for that. Let still bots go rigid, and the swarm bridges gaps as well: the best runs fill almost all of a target that perfect placement only half fills.',
          stats: [['0.94 vs 0.87', 'filled: swarm vs perfect placement'], ['0.88 vs 0.67', 'on shapes it never saw'], ['22,545', 'weights']],
          media: { img: 'k-emergent-scaffold.png', w: 1842, h: 636, blend: true, alt: 'Three targets on top: a bridge, a T and a mushroom. Below each, what the swarm built, with extra bots stacked as pillars under the overhangs.', caption: 'Top: the target. Bottom: what the swarm built. The orange bots sit outside the target, holding it up.' },
          snag: 'The journal’s own rule: “‘1 seed’ is not a finding.” The from-scratch gap crossing rests on one seed. Everything stopped on Nov 5 when the GPU machines were released, and 3D was never reached.',
          links: [['Lattice notes', file(EMG, 'emergent/lat/README.md')]],
        },
      ],
    },
    {
      month: 'Next', day: '',
      entries: [
        {
          title: 'Can a model beat the rules?', state: 'open',
          body: 'So far the trained 3D model copies the rules. It doesn’t beat them. The next run trains on the wall, arch and tower, then tests on a stepped pyramid it has never seen. After that comes reinforcement learning, to find out whether training can discover something nobody would write by hand, like using fewer support pillars.',
          links: [['What needs fixing first', file('main', 'textbook/L2-from-rules-to-a-model.md')]],
        },
        {
          title: 'Forty bots on a real floor', state: 'open',
          body: 'Everything above is simulation. The first hardware is the flat one: forty puck-sized bots that carry a load across a floor together. Three rounds of prototypes come before the batch.',
          links: [['The plan', '#carry']],
        },
      ],
    },
  ];

  /* ---------------------------------------------------------------------- */
  /* Reading list. `use` says, honestly, what the work did for this project. */

  const research = [
    {
      id: 'kilobot', title: 'Kilobots',
      pic: { img: 'p2-kilobot-k.jpg', ratio: '4/3', alt: 'Simulated robots, drawn as dots, filling in the letter K.', caption: 'Our rebuild: 150 simulated robots forming a K.' },
      lede: 'Radhika Nagpal’s group at Harvard showed a thousand cheap robots can build a shape with no one in charge. Our swarm work starts there.',
      items: [
        { t: 'Programmable self-assembly in a thousand-robot swarm', a: 'Rubenstein, Cornejo, Nagpal', v: 'Science, 2014', u: 'https://doi.org/10.1126/science.1254295',
          d: '1,024 simple robots arrange themselves into a star and a letter K using only local rules.',
          use: 'We rebuilt this algorithm with 150 simulated bots, and kept its ideas: a shared map of the shape, and hop counts relayed bot to bot.' },
        { t: 'Kilobot: a low cost scalable robot system for collective behaviors', a: 'Rubenstein, Ahler, Nagpal', v: 'ICRA, 2012', u: 'https://doi.org/10.1109/ICRA.2012.6224638',
          d: 'The robot itself: cheap and simple enough to build by the thousand.',
          use: 'Its measured infrared ranging is one of the inputs to our model of what a real bot can sense.' },
        { t: 'Collective transport of complex objects by simple robots', a: 'Rubenstein, Cabrera, Werfel, Habibi, McLurkin, Nagpal', v: 'AAMAS, 2013', u: 'https://www.ifaamas.org/Proceedings/aamas2013/docs/p47.pdf',
          d: 'Robots that know only the direction of the goal carry awkward objects together, with no explicit coordination.',
          use: 'The closest prior work to our first hardware demo.' },
        { t: 'Designing collective behavior in a termite-inspired robot construction team', a: 'Werfel, Petersen, Nagpal', v: 'Science, 2014', u: 'https://doi.org/10.1126/science.1245842',
          d: 'Termite-inspired robots build 3D structures with no leader, reacting only to what has already been built.',
          use: 'The same bargain as our cube bots: local sensing, and a structure the builders climb on.' },
      ],
    },
    {
      id: 'google', title: 'Google and Google DeepMind',
      pic: { img: 'k-mujoco-6bots.jpg', ratio: '4/3', alt: 'Six ball-and-arm microbots on a checkered floor in a physics simulator.', caption: 'Microbot v1 in MuJoCo, Google DeepMind’s physics engine.' },
      lede: 'The tools we compute with, and the idea that one small learned rule, copied everywhere, can grow and regrow a whole.',
      items: [
        { t: 'Growing Neural Cellular Automata', a: 'Mordvintsev, Randazzo, Niklasson, Levin', v: 'Distill, 2020', u: 'https://distill.pub/2020/growing-ca/',
          d: 'One small neural rule, shared by every cell, grows an image from a single seed and regrows it after damage.',
          use: 'Why we train with damage: regeneration has to be taught. It is also the blueprint for our planned 3D self-healing phase.' },
        { t: 'Relational inductive biases, deep learning, and graph networks', a: 'Battaglia, Hamrick, Bapst and 24 others', v: 'arXiv, 2018', u: 'https://arxiv.org/abs/1806.01261',
          d: 'Defines the graph network: models that reason over things and the relations between them.',
          use: 'The source of the “shared swarm state” experiments in the flow swarm, and the family our message-passing controllers belong to.' },
        { t: 'Structured agents for physical construction', a: 'Bapst, Sanchez-Gonzalez, Doersch, Stachenfeld, Kohli, Battaglia, Hamrick', v: 'ICML, 2019', u: 'https://arxiv.org/abs/1904.03177',
          d: 'Agents that see a scene as objects and graphs learn to build with blocks, and generalise to bigger scenes.',
          use: 'Background reading for the move from hand-written rules to a trained builder.' },
        { t: 'Blocks Assemble! Learning to assemble with large-scale structured reinforcement learning', a: 'Ghasemipour, Freeman, David, Gu, Kataoka, Mordatch', v: 'arXiv, 2022', u: 'https://arxiv.org/abs/2203.13733',
          d: 'Graph-based policies trained at scale assemble magnetic blocks into blueprints they have never seen.',
          use: 'Informed the design of the trained 3D builder.' },
        { t: 'Neural message passing for quantum chemistry', a: 'Gilmer, Schoenholz, Riley, Vinyals, Dahl', v: 'ICML, 2017', u: 'https://arxiv.org/abs/1704.01212',
          d: 'Frames graph networks as message passing: each node sends, gathers and updates on messages from its neighbours.',
          use: 'Our newest 3D controller does exactly this between touching bots, three rounds a step.' },
        { t: 'JAX', a: 'Bradbury, Frostig, Hawkins, Johnson and others', v: 'Software', u: 'https://github.com/jax-ml/jax',
          d: 'NumPy-style Python that can be differentiated, vectorised and compiled for a GPU.',
          use: 'The first three phases are written in it.' },
        { t: 'MuJoCo', a: 'Google DeepMind', v: 'Software', u: 'https://mujoco.org/',
          d: 'An open-source physics engine for robots and contact.',
          use: 'Where microbot v1’s CAD meshes learned they can’t walk the way we assumed.' },
        { t: 'Particle Lenia', a: 'Mordvintsev, Niklasson, Randazzo', v: 'Google Research, 2022', u: 'https://google-research.github.io/self-organising-systems/particle-lenia/',
          d: 'Artificial life made of free-moving particles instead of grid cells.',
          use: 'Not something we built on. It is the closest relative of our particle swarms, and it runs in your browser.' },
      ],
    },
    {
      id: 'learning', title: 'How our swarms learn',
      pic: { img: 'rs-lizard.jpg', ratio: '1/1', alt: 'A lizard made of about a thousand green dots.', caption: 'A learned swarm: 1,024 bots, the same trained network in each.' },
      lede: 'The papers behind each trained controller in the notebook.',
      items: [
        { t: 'Neural Particle Automata: learning self-organizing particle dynamics', a: 'Kim, Pajouheshgar, Süsstrunk, Jakob, Park', v: 'arXiv, 2026', u: 'https://arxiv.org/abs/2601.16096',
          d: 'Turns each cell of a cellular automaton into a moving particle, then trains the swarm to grow shapes.',
          use: 'The lizard is a reimplementation from this paper’s equations.' },
        { t: 'Flow matching for generative modeling', a: 'Lipman, Chen, Ben-Hamu, Nickel, Le', v: 'ICLR, 2023', u: 'https://arxiv.org/abs/2210.02747',
          d: 'Trains a generative model by learning a velocity field along simple paths from noise to data.',
          use: 'In the flow swarm, that velocity field is literally where each bot should move next.' },
        { t: 'Improving and generalizing flow-based generative models with minibatch optimal transport', a: 'Tong, Fatras, Malkin, Huguet, Zhang, Rector-Brooks and others', v: 'TMLR, 2024', u: 'https://arxiv.org/abs/2302.00482',
          d: 'Pairs noise with data by optimal transport so the learned paths are straighter.',
          use: 'How each starting pile is matched to its target shape during training.' },
        { t: 'Set Transformer', a: 'Lee, Lee, Kim, Kosiorek, Choi, Teh', v: 'ICML, 2019', u: 'https://arxiv.org/abs/1810.00825',
          d: 'Attention for sets: the output doesn’t depend on the order of the inputs.',
          use: 'The flow swarm’s network. No bot has a number or a rank.' },
        { t: 'Gen-Swarms: adapting deep generative models to swarms of drones', a: 'Plou, Pueyo, Martinez-Cantin, Schwager, Murillo, Montijano', v: 'ECCV Workshops, 2024', u: 'https://arxiv.org/abs/2408.15899',
          d: 'Flow-matching shape generators adapted to drone shows, with collision-aware motion.',
          use: 'The closest template for the flow swarm.' },
        { t: 'Mean-shift exploration in shape assembly of robot swarms', a: 'Sun, Zhou, Ma, Li, Groß, Chen and others', v: 'Nature Communications, 2023', u: 'https://doi.org/10.1038/s41467-023-39251-5',
          d: 'Robots give up crowded spots and move toward unfilled parts of the shape. Shown with 50 real ground robots.',
          use: 'The baseline that matters. Our hand-written rule is a simplified cousin, and it is the bar every learned run is measured against.' },
        { t: 'A reduction of imitation learning and structured prediction to no-regret online learning', a: 'Ross, Gordon, Bagnell', v: 'AISTATS, 2011', u: 'https://proceedings.mlr.press/v15/ross11a.html',
          d: 'DAgger: let the learner drive, have the expert correct the states it actually reaches, repeat.',
          use: 'How the 3D policy went from copying the rules to building on its own.' },
        { t: 'Learning decentralized controllers for robot swarms with graph neural networks', a: 'Tolstaya, Gama, Paulos, Pappas, Kumar, Ribeiro', v: 'CoRL, 2019', u: 'https://arxiv.org/abs/1903.10527',
          d: 'Local controllers learn to imitate a central one, using only messages relayed by neighbours.',
          use: 'The pattern our cube bots follow: a teacher that sees everything, students that see only their neighbours.' },
        { t: 'Evolution strategies as a scalable alternative to reinforcement learning', a: 'Salimans, Ho, Chen, Sidor, Sutskever', v: 'arXiv, 2017', u: 'https://arxiv.org/abs/1703.03864',
          d: 'Simple, massively parallel evolution strategies can compete with reinforcement learning.',
          use: 'The kind of training that found scaffolding on the lattice, scored on one number.' },
        { t: 'Learning phrase representations using RNN encoder-decoder for statistical machine translation', a: 'Cho, van Merriënboer, Gulcehre, Bahdanau, Bougares, Schwenk, Bengio', v: 'EMNLP, 2014', u: 'https://arxiv.org/abs/1406.1078',
          d: 'Introduces the gated recurrent unit, a compact memory cell.',
          use: 'The memory inside each bot of the newest 3D controller.' },
        { t: 'Flocks, herds and schools: a distributed behavioral model', a: 'Reynolds', v: 'SIGGRAPH, 1987', u: 'https://www.red3d.com/cwr/boids/',
          d: 'Three local rules, separation, alignment and cohesion, are enough to make a flock.',
          use: 'Our flock is this.' },
      ],
    },
    {
      id: 'modular', title: 'Modular robots and programmable matter',
      pic: { img: 'rs-ring.png', ratio: '410/382', blend: true, alt: 'Six ball-and-arm microbots docked tip to port into a hexagonal ring.', caption: 'Microbot v1: six bots docked into a ring.' },
      lede: 'The hardware lineage, and the maths that says cube bots can reach any shape.',
      items: [
        { t: 'M-Blocks: momentum-driven, magnetic modular robots', a: 'Romanishin, Gilpin, Rus', v: 'IROS, 2013', u: 'https://doi.org/10.1109/IROS.2013.6696971',
          d: 'Cubes with no external moving parts flip, climb and snap together using a flywheel and magnets.',
          use: 'Our pivot move is the M-Blocks move: a cube rolling over its neighbour’s edge.' },
        { t: 'A universal in-place reconfiguration algorithm for sliding cube-shaped robots in a quadratic number of moves', a: 'Abel, Akitaya, Kominers, Korman, Stock', v: 'SoCG, 2024', u: 'https://arxiv.org/abs/0802.3414',
          d: 'Any connected shape of sliding cubes can become any other in a number of moves that grows with the square of the cube count.',
          use: 'The theory behind our slide move.' },
        { t: 'Universal reconfiguration of facet-connected modular robots by pivots: the O(1) Musketeers', a: 'Akitaya, Arkin, Damian, Demaine and 7 others', v: 'Algorithmica, 2021', u: 'https://arxiv.org/abs/1908.07880',
          d: 'Pivoting square modules can reach any shape, given a handful of extra helper modules.',
          use: 'The same trick as our spare bots: a few extra units keep a reshaping swarm from getting stuck.' },
        { t: 'Robot pebbles: one centimeter modules for programmable matter through self-disassembly', a: 'Gilpin, Knaian, Rus', v: 'ICRA, 2010', u: 'https://doi.org/10.1109/ROBOT.2010.5509817',
          d: 'One-centimetre cubes that hold on to each other with switchable magnets.',
          use: 'The precedent for the electro-permanent magnet in microbot v1’s connector.' },
        { t: 'Programmable matter', a: 'Goldstein, Campbell, Mowry', v: 'IEEE Computer, 2005', u: 'https://doi.org/10.1109/MC.2005.198',
          d: 'The Claytronics vision: huge numbers of tiny robots that rearrange themselves into physical objects.',
          use: 'The long-term goal, stated twenty years before us.' },
        { t: 'Ultralight, strong, and self-reprogrammable mechanical metamaterials', a: 'Gregg, Catanoso, Formoso and 8 others', v: 'Science Robotics, 2024', u: 'https://doi.org/10.1126/scirobotics.adi2746',
          d: 'NASA’s ARMADAS: three robots assemble a shed-sized structure from hundreds of identical lattice blocks.',
          use: 'Proof that lattice structures built by robots can be strong, which is the question our strength limit keeps asking.' },
        { t: 'Modular self-reconfigurable robot systems', a: 'Yim, Shen, Salemi, Rus, Moll, Lipson, Klavins, Chirikjian', v: 'IEEE Robotics & Automation Magazine, 2007', u: 'https://doi.org/10.1109/MRA.2007.339623',
          d: 'The field’s standard overview: what exists, what works, and the grand challenges.',
          use: 'Start here if this is all new.' },
      ],
    },
    {
      id: 'transport', title: 'Warehouses and moving things together',
      pic: { transport: 0, ratio: '1000/560', caption: 'Our version, as a concept: floor bots under a pallet.' },
      lede: 'What our first hardware demo borrows from, and what it is trying to do without.',
      items: [
        { t: 'Coordinating hundreds of cooperative, autonomous vehicles in warehouses', a: 'Wurman, D’Andrea, Mountz', v: 'AI Magazine, 2008', u: 'https://doi.org/10.1609/aimag.v29i1.2082',
          d: 'The Kiva paper: hundreds of small robots lift shelves and bring them to human pickers.',
          use: 'The system that became Amazon’s floor robots, and the shape of our first demo.' },
        { t: 'Amazon launches a new AI foundation model to power its robotic fleet and deploys its 1 millionth robot', a: 'Scott Dresser', v: 'About Amazon, 2025', u: 'https://www.aboutamazon.com/news/operations/amazon-million-robots-ai-foundation-model',
          d: 'Amazon’s own account of its fleet, and of DeepFleet, the model that coordinates it.',
          use: 'The scale central coordination has reached. We are asking how far you get with none.' },
        { t: '4 cool facts about Hercules, the small-but-mighty robot in Amazon’s fulfillment centers', a: 'Amazon staff', v: 'About Amazon, 2023', u: 'https://www.aboutamazon.com/news/operations/amazon-hercules-robot',
          d: 'The drive unit that slides under a shelf, lifts up to 1,250 pounds and reads coded markers on the floor.',
          use: 'The robot people picture when we say “floor bots”.' },
        { t: 'DeepFleet: multi-agent foundation models for mobile robots', a: 'Agaskar, Siva, Pickering and 18 others', v: 'arXiv, 2025', u: 'https://arxiv.org/abs/2508.08574',
          d: 'Models trained on warehouse fleet data to predict how large groups of mobile robots will move.',
          use: 'The learned, centralised counterpart to what we are attempting.' },
        { t: 'Occlusion-based cooperative transport with a swarm of miniature mobile robots', a: 'Chen, Gauci, Li, Kolling, Groß', v: 'IEEE Transactions on Robotics, 2015', u: 'https://doi.org/10.1109/TRO.2015.2400731',
          d: 'Small robots push a large object from wherever it hides the goal from them. No communication needed.',
          use: 'The simplest pushing rule we know of, and a candidate for the demo.' },
        { t: 'Cooperative transport by ants and robots', a: 'Kube, Bonabeau', v: 'Robotics and Autonomous Systems, 2000', u: 'https://doi.org/10.1016/S0921-8890(99)00066-4',
          d: 'How ants carry prey together, as a model for robots that push a box without talking.',
          use: 'Where the idea of robots pushing together without talking comes from.' },
        { t: 'Cooperative object transport in multi-robot systems: a review', a: 'Tuci, Alkilabi, Akanyeti', v: 'Frontiers in Robotics and AI, 2018', u: 'https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2018.00059/full',
          d: 'A survey of how robot teams move objects, sorted into pushing, grasping and caging.',
          use: 'Our menu of options for the demo.' },
        { t: 'Omnidirectional wheeled mobile robots', a: 'Lynch, Park', v: 'Modern Robotics, section 13.2', u: 'https://modernrobotics.northwestern.edu/nu-gm-book-resource/13-2-omnidirectional-wheeled-mobile-robots-part-1-of-2/',
          d: 'The wheel speeds a three-omni-wheel robot needs for any motion you ask of it.',
          use: 'The maths our flat bot will drive on.' },
      ],
    },
  ];

  const watch = [
    ['Watch a thousand Kilobots assemble', 'IEEE Spectrum, video', 'https://www.youtube.com/watch?v=G1t4M2XnIhI'],
    ['Grow and damage a neural cellular automaton', 'Distill, interactive', 'https://distill.pub/2020/growing-ca/'],
    ['M-Blocks flipping and climbing', 'MIT News, 2013', 'https://news.mit.edu/2013/simple-scheme-for-self-assembling-robots-1004'],
    ['Three robots build a shelter for NASA', 'NASA, 2024', 'https://www.nasa.gov/general/robot-team-builds-high-performance-digital-structure-for-nasa/'],
    ['Three engineers, hundreds of robots, one warehouse', 'IEEE Spectrum, 2008', 'https://spectrum.ieee.org/three-engineers-hundreds-of-robots-one-warehouse'],
    ['How Disney animated the microbots in Big Hero 6', 'SIGGRAPH, 2015', 'https://history.siggraph.org/learning/procedural-animation-technology-behind-microbots-in-big-hero-6'],
  ];

  return { GH: GH, days: days, research: research, watch: watch };
})();
