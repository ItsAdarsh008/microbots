# The microbots site

A static site for the project. The simulators come first (the 3D cube bots, the healing lizard, the flowing swarm),
then the first job for the hardware (carrying loads across a floor), then the lab notebook and the reading list.
No build step and no dependencies.

## Look at it

```powershell
cd site
python -m http.server 8000      # then open http://localhost:8000
```

Use a local server rather than opening `index.html` from disk: the live simulators load in frames.

## What's where

| Path | What it is |
| --- | --- |
| `index.html` | The page. Hero, simulator sections and the first-job section are written here. Its CSS and JS links end in `?v=YYYYMMDD`: bump it when you change those files, or browsers keep serving their cached copies. |
| `js/content.js` | **All lab-notebook entries and the reading list.** Add a milestone by adding one object; the file's header explains the fields. |
| `js/site.js` | Runs the hero (which switches between the 3D simulator and the 2D swarm), the lizard, playback and the carrying story, and builds the notebook. |
| `js/transport.js` | The first-job animations: five scenes (carry, a bot dies, mixed sizes, odd shapes, swapping out to charge) on one stage. The page changes scene as you scroll. Scripted concepts, not simulations. |
| `js/swarm-player.js` | Plays back recorded runs of the learned 2D swarm on a canvas. It draws recorded positions; it does not simulate. |
| `css/site.css` | The theme. Its header comment states the rules. |
| `skeletons.html` | Design notes: the theme, and four layouts for the in-depth part. Not linked from the page. |
| `demos/sandbox/` | The linking sandbox, copied from `linking/sandbox/index.html` on `main`, plus one line that loads `demos/embed-sandbox.js`. |
| `demos/lizard/` | The particle demo, copied from `phase3/npa/web/` on `phase3-npa-particle-nca` (own weights only), plus one line that loads `demos/embed-lizard.js`. **Changed from the original:** the simulation runs in `worker.js`, and `index.html` only draws the frames it sends back. One step takes ~20 ms, and on the page's thread it made the whole site stutter. |
| `demos/embed-*.js` | Turn each demo into a bare stage when its URL has `?embed`: hide the panels, restyle, take commands from the page, report numbers back. They press the demos' own controls; the simulations are unchanged. Without `?embed` they do nothing. |
| `data/swarm-*.js` | Recorded swarm runs, from `pitch/data/swarm.js` on `pitch-3d`, split by where they are used: `top` (six shapes for the hero), `more` (the 24 unseen shapes and the cut-and-refill run), `pucks` (the 40-bot run). |
| `media/` | Clips and images. `hero-arch*.mp4` is a frame-by-frame recording of the embedded sandbox (902-bot arch: build, cut, repair). `heal-lizard.mp4` is the same for the lizard (head wiped, foot torn off, both regrow); the live lizard only loads when someone clicks Take control, the clip or a damage button. |
| `fonts/` | Handjet and IBM Plex Sans, both under the SIL Open Font License, self-hosted. |

## How the hero decides what to show

The hero always opens on the 3D simulator, then alternates between two scenes about every eleven seconds until someone clicks or drags: the 3D simulator,
and the 2D swarm (a recorded run, with bots still in motion drawn in orange). The two buttons under the tagline pick one.

For the 3D scene, everyone gets the recorded clip, and "Take control" swaps in the live simulator. It used to load behind the
clip on desktops to test the machine, but it shares the page's main thread, and that test cost seconds of it just as people
start scrolling. The simulator drops its shadows, then its resolution, if it can't keep up.

`distanceField` in the sandbox shares its cell tests across the maps one step builds (about 3x faster per step). The change is
in `linking/sandbox/index.html` too, so the refresh below keeps it; a seeded run gives the same bot positions as before.

## Refresh the copied demos

```bash
git show main:linking/sandbox/index.html > site/demos/sandbox/index.html
printf '
<script src="../embed-sandbox.js?v=20261203e"></script>
' >> site/demos/sandbox/index.html

for f in npa.js target.js weights/ours.js; do
  git show origin/phase3-npa-particle-nca:phase3/npa/web/$f > site/demos/lizard/$f
done
```

Don't copy the lizard's `index.html` over: the site's version hands the simulation to `worker.js` (see the table above).
If the original's page changes, carry those changes across by hand.

`embed-sandbox.js` reaches into the sandbox by name (`scene`, `cubes`, `sun`, `tick`, `pickShape`, the control ids).
If those are renamed in the sandbox, update the embed script to match.

A new clip for the notebook: `ffmpeg -i in.gif -an -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p" -c:v libx264 -crf 24 -movflags +faststart site/media/name.mp4`,
plus a poster frame saved as `site/media/name.jpg`. Then reference it as `media: { video: 'name' }`.

## Put it online

The folder is self-contained, so any static host works: point it at `site/`. Nothing in it is deployed anywhere yet.
Notebook links go to this GitHub repo, so they only resolve for people who can see the repo.
