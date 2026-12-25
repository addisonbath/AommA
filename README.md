# AommA

[![tests](https://github.com/addisonbath/AommA/actions/workflows/ci.yml/badge.svg)](https://github.com/addisonbath/AommA/actions/workflows/ci.yml)

AommA turns a phone scan of a room into an editable 3D twin, and is a working testbed for a harder question: how to
let an AI agent improve a pipeline without letting it fool itself.

Where it stands: on Apple's ARKitScenes train and dev rooms the twin holds about a third of the objects its frames
saw, one box each, against 81% if every stage were right. The pipeline is being rebuilt stage by stage to close that
gap, each change judged by a rule written before it runs; no held-out score yet, by design.
[Results](https://addisonbath.github.io/AommA/results.html#ch2) shows the measures and one room.

<img src="docs/showcase/office-after/instances.jpg" width="560" alt="OfficeA's scan fused into 2 cm cells, each thing found in its own colour">

*OfficeA (a dev room), fused from 80 phone frames and split into the things found, one colour each.*

It is an agent harness rather than one model. It coordinates a vision-language model, segmentation, depth and
image-to-3D models on GPU servers, and headless Blender, all running locally on two Macs. Each step is judged by
measurement against data the run never saw, never by asking a model whether the result looks right.

## Two chapters

- **Chapter 1, one photo to a 3D scene (12 November to 4 December 2026).** A single photo of a room became a USD
  scene: the room's shell, every object in it as a box, then a generated model posed in each box. It is finished and
  frozen as the [`chapter-1` release](https://github.com/addisonbath/AommA/releases/tag/chapter-1); what it found is
  [below](#chapter-1-one-photo-to-a-3d-scene).
- **Chapter 2, a phone scan to an editable twin, improved by an agent loop (from 4 December 2026).** A scan becomes
  a twin of the room, and an agent proposes changes to the pipeline that a harness it cannot edit accepts or rejects.
  This is the work in progress, and the code in this repository.

## Why chapter 2

Two rooms I had never looked at showed that chapter 1 had fitted the rooms it was built on: the walls right on 85%
of runs there and 36% on the new rooms. No constant had been tuned to the test rooms; the choice of which fixes to
make was. So the project changed course:

- **A scan, not a photo.** A phone scan (camera frames, LiDAR depth, poses, ARKit's mesh) becomes an editable USD
  twin of the room, each wall and piece of furniture a separate object, to be reviewed in a visionOS headset laid
  over the real room. One photo stays as a stretch goal, scored on the same benchmark.
- **Rooms, not shots.** Development and held-out rooms come from Apple's public ARKitScenes, split by room before any
  was opened, with a stationary laser scanner's depth as truth independent of the phone.
- **From an agent to a loop that improves the pipeline.** Chapter 1 tried agents inside the pipeline (a critic that
  fixed its own objects: 2 of 12 fixes helped) and beside it (a model planning its own experiments). The loop that
  really improved it was me approving Claude Code's fixes, and that loop overfit. Chapter 2 makes the improvement loop
  itself the product, with a judge the agent can't edit.
- **An agent proposes; the harness decides.** A change is registered before it runs, judged on development rooms by
  paired intervals bootstrapped by room, confirmed on 35 held-out rooms the agent sees only in aggregate, and stopped
  as a block if the held-out rooms stop keeping its gains.

The story in three parts: [what broke](https://addisonbath.github.io/AommA/writeups/held-out.html), [deciding the pivot](https://addisonbath.github.io/AommA/writeups/pivot-plan.html), and
[chapter 2's plan](https://addisonbath.github.io/AommA/writeups/chapter2.html).

## Open models, no billed tokens

Every model the pipeline calls runs locally on open weights: SAM 3.1 segments the scan's frames and Qwen 4 names
each object once; in the one-photo path MoGe estimates depth, Pixal3D generates objects and FLUX.2 klein edits images.
Each was chosen against alternatives on the same inputs and a measure written down first (a 125B preview and a
coding-tuned model both lost to smaller general ones; as the namer, gemma4 and Claude Opus 5.5 named no more objects
right than Qwen 4). Across every run kept, tens of thousands of model calls are recorded and none was billed: Opus's
naming test ran through Claude Code on a flat subscription, which is also what development uses.
[Open models, measured](https://addisonbath.github.io/AommA/writeups/open-models.html) has the comparisons.

## My role

I am the only person on the project. Who does what:

- **I decide** what it is for, how every result is judged (the held-out rooms, the rules written before each run,
  which measure leads), and every change to the results or the rules. I scan the rooms and judge the twins by eye.
- **Claude Code** plans, writes and reviews most of the code to conventions I set, runs the experiments and drafts
  the write-ups, which I edit and approve. In the write-ups, "I" means the project under my direction.
- **A local Qwen model** writes bounded pieces with an independent check. Neither agent accepts its own work: the
  harness does, and I audit.

Here are a few of the key decisions I have made.

- **The evaluation.** Held-out rooms, bars agreed before fixes, a change to a measure judged as a decision of its
  own, noise floors from repeat builds, an end-to-end score on every round: the habits that caught chapter 1's
  overfitting, and the protocol chapter 2's loop runs under (block sizes, intervals, the half-the-gain stop rule, the
  audit's sampling, the held-out set's size). The plan was to set the smallest gain worth accepting by eye; I can't
  judge depth reliably below about 5 cm on one twin, and that limit is per twin, not on a mean over rooms. So the
  floor is the smallest gain the held-out rooms can confirm (1.3 cm), and the audit checks on real changes whether
  what the score accepts is visible. The audit did its job in block 2: it reopened both accepted changes.
- **The calls that changed the project.** Holding rooms out before I needed them; "build only what is measured" (no
  scale from standard heights, no floor placed out of view); dropping RoomPlan; the pivot itself; scoring on the
  pixels an input actually saw; after block 2, the twin's form as a checked rule and objects ahead of depth; and
  when the boxes stopped improving by eye though the measure rose, stopping the hand fixes to rebuild the pipeline
  from its inputs up, each stage against its simplest version and its truth.
- **Seeing what the loop is blind to.** The loop accepts a change only for a mean gain it can confirm, so some
  things it misses by design, and finding them is mine. The first I raised: a change that makes the score less noisy
  without raising it can never pass. Asking the model each decisive question three times and taking the majority
  would cut its occasional flipped answers, but gains under a tenth of the smallest gain the loop accepts. Others on
  the list: real gains each too small to confirm, rare severe failures with a small average cost, and whatever the
  score doesn't measure. Those are decided outside the loop, by me.
- **Checking the agents' reasoning, not just their results.** Claude proposed that each change's branch start at its
  baseline's exact commit. I caught that this contradicted its own argument that only what a build reads matters: it
  would have frozen the harness, the rounds and the dashboard for a whole block, and the loop's own merges would have
  changed the code mid-block anyway. The rule now counts what a build reads by exclusion, checks it at every attempt,
  and merges accepted changes at the block's end.
- **Directing the agents.** Claude Code plans, writes and reviews code to conventions I set (`CLAUDE.md` in the
  private repo). A local Qwen model, chosen after a calibration on tasks with known answers, writes bounded pieces
  with an independent check, such as the second scorer. When it kept failing a task in loops of rereading files,
  the fix had been splitting tasks smaller; I suspected its context window and had it tested overnight. At 64k
  tokens it ran out of time both times; at 128k it finished the whole task both times, in 10 and 18 minutes, with
  the same result as the split version. Neither agent accepts its own work: the harness does, and I audit.
- **The rooms and the review.** I scan rooms with the capture app and a printed calibration board, run the two-Mac
  setup, and judge sampled results by eye in the dashboard's Review tab.

## Status

The pipeline is built end to end on the whole walk: fused depth, a shell from geometry, things found once in 3D,
named once by the vision model, one box each. The loop is built too, with its floors and noise set from 35 held-out
rooms. Its second block showed that a depth score can be won by giving up the twin's form, so the form is now a
checked rule, and objects, measured against Apple's CA-1M boxes, lead. Hand fixes raised the object measure but not
the boxes I could see were right, so since 18 December the pipeline is being rebuilt from its inputs up: every frame of
the walk given, truth put in place of one stage at a time to find where the error is (boxes and instances hold most
of it), and each stage kept only if it beats its simplest version. Fuse stays as it was; box fit is now one step where
it was four, and matches at least as many objects. SAM's masks earned their place over geometry alone, and are read
from 1 frame in 4 for a quarter of SAM's time. The shell's walls now stand to their full measured height. The
instances are next. The loop waits until the rebuild is done.
What is built and what comes next, kept current with each publish:
[where it stands](https://addisonbath.github.io/AommA/writeups/chapter2.html#where-it-stands). The site's
[results](https://addisonbath.github.io/AommA/results.html#ch2) show the rebuild so far: where the error is, what each
stage earned and what it cost, a change judged by a rule written before it ran, and one dev room a week apart.

Train and dev numbers are published; none from the held-out or test rooms until the test rooms on my own phone are
scored. Chapter 2's rules are [`specs/loop-protocol.md`](specs/loop-protocol.md), their numbers and reasons
[`config/protocol.json`](config/protocol.json), and the score [`specs/score.md`](specs/score.md).

## How a change is judged

1. **Failure groups** (`aomma loop-groups`): the score's error split by what is wrong and where, ranked by cost.
2. **Registration** (`proposals.py`): the target, the hypothesis and the expected gain, written once and hashed into
   an append-only ledger (`loopledger.py`). Two attempts at most.
3. **Dev** (`aomma e2e-compare`, `acceptance.py`): built with the change in both conditions (scan depth must gain,
   photo must not lose), paired by room, input and view; the 95% interval must be a gain that clears the floor, and no
   other score may be worse.
4. **Val**: 35 held-out rooms, a one-sided 80% interval; agents see only the aggregate.
5. **Blocks** (`blocks.py`): every 3, 3, then 5 decided changes, val is re-measured with the accepted ones on; the
   loop stops if it kept less than half the summed dev gains, or got worse beyond its noise.
6. **Merge and audit** (`aomma loop-merge`, `audit.py`): I merge one change at a time, and judge a seeded sample by
   eye in the dashboard, before and after side by side; two "worse" of three reopens an accepted change.
7. **The record** (`loop/`): every step above is an entry in the ledger, and a weekly digest (`aomma loop-digest`) is
   written from it alone.

## Quick start

What each part needs:

- **The tests:** Python 3.12 and [uv](https://docs.astral.sh/uv/), nothing else; no model servers, Blender or data.
  CI runs them and the linter on every push.
- **`aomma demo`:** Blender, for the render (the USD scene is written without it).
- **Building a run** (`staged`, and the ARKitScenes commands below): an Ollama vision model (Qwen 4, 35B), ComfyUI
  servers with the models the `workflows/` name (SAM 3, MoGe, Pixal3D, FLUX.2 klein), and Blender. Developed on two
  Apple-silicon Macs, the model servers on one with 128 GB of memory; a vision model and image-to-3D need most of it.
- **ARKitScenes:** nothing to set up; the commands download what they use from Apple (a room's recording is about
  0.8 GB, median).

Only the tests are checked away from the two Macs the project was developed on (by CI); the demo and the build path
have run only there.

```sh
uv sync
uv run pytest                                     # about 990 tests, under a minute
uv run aomma demo                                 # a hand-authored scene: runs/<timestamp>-demo/{scene.usda,render.png}
uv run aomma staged path/to/photo.jpg --foreground  # one photo to a box layout: shell, masks, labels, boxes
uv run aomma dashboard                            # runs, jobs, rounds and the Review tab at http://localhost:8765
```

On ARKitScenes, with our frozen splits and shot roles in `datasets/arkitscenes/`. The recordings and Apple's index
files are Apple's, under the [ARKitScenes licence](https://github.com/apple/ARKitScenes/blob/main/LICENSE) (personal,
non-commercial use), and are not in this repository: the commands download them from Apple, and check the index files
against the checksums the splits were drawn from.

```sh
uv run aomma arkitscenes-fetch --role dev --count 3                # download dev rooms in their frozen order
uv run aomma arkitscenes-import --role dev --condition depth       # a run per input shot
uv run aomma staged runs/<run> --foreground                        # build each run to its box layout
uv run aomma e2e-score runs/<runs...> --into out/after             # render at the held-back views, score in cm
uv run aomma e2e-compare out/before out/after --into out/compare   # paired by room, input and view
uv run aomma e2e-accept --split dev out/compare                    # the acceptance rule's verdict
```

Building a run needs the model servers named in `config/default.yaml`: an Ollama vision model, and ComfyUI with the SAM 3,
MoGe and image-to-3D workflows in `workflows/`. They default to this machine. Put other addresses in
`config/local.yaml` (not in git), which is laid over the defaults key by key:

```yaml
vlms:
  local:
    url: http://gpu-box:11434
comfy:
  light: [http://gpu-box:8189]
  heavy: [http://gpu-box:8188]
```

Rendering uses headless Blender. Set `AOMMA_BLENDER` if it is not at
`/Applications/Blender.app/Contents/MacOS/Blender`.

## Rounds

Experiments run as rounds from plan files: `uv run aomma round <plan>.toml`, pinned to a commit and detached
(`--on <machine>` or `--on auto` to run on the other machine). A plan's header says what it expects before it runs.
A round refuses a plan that judges runs without checking which switches built them, and one that names held-out data
without saying how it uses it.

## Code layout

- `src/aomma/cli.py`, `commands/`: the `aomma` entry point, and each command's arguments and handler by group
- `src/aomma/pipeline/`: building a run stage by stage: `venue.py` for a scan (one run per room), the rest the
  one-photo path (shell, large and small items, box layout, models, poses)
- `src/aomma/stages/`: the stages' algorithms. For a scan: `fuse`, `fusedshell`, `masks` and `samcache` (SAM's
  masks, asked once per frame read), `instances`, `meaning`, `shape` (box fit), `twin`. For one photo: survey, shell, wall
  confirm, large and small items, labels, boxes, pose
- `src/aomma/data/capture.py`: the scan contract and `inputs`, the only way a run gets capture data, by its condition
- `src/aomma/data/arkitscenes.py`, `walk.py`: ARKitScenes as development and held-out data: splits, frames turned
  upright, laser references; the walk's draw of which frames a run is given and which judge it
- `src/aomma/scoring/endtoend.py`, `score2.py`: the end-to-end score, twice; paired comparisons and the MDE;
  `failures.py`, its failure groups; `objectkey.py`, the object measure against CA-1M; `form.py`, the twin's form;
  `paired.py`, the exact paired test; `venuebuilt.py`, the venue built
- `src/aomma/loop/`: the loop's rules and ledger (`acceptance`, `loopledger`, `proposals`, `blocks`), the harness its
  commands run (`harness`), the audit and its draw (`audit`, `auditdraw`), the digest (`digest`), and everything it
  may change, registered with its reason (`switches`, `tunables`)
- `loop/`: the loop's record: the ledger, each proposal's registration, the weekly digests
- `src/aomma/ops/`: rounds, the second machine, mirroring, the GPU queue; `vlm/`: recorded asks, one asker at a time
- `src/aomma/judges/`, `references/`: chapter 1's gate judges and the references they read; `references/oracles.py`,
  truth put in place of one stage of a built run
- `src/aomma/backends/`, `usd/`, `render/`: model servers, USD assets and scenes, the Blender renderer
- `src/aomma/dashboard/`: the web dashboard, the Review tab, and the capture apps' API
- `specs/score.md`, `config/protocol.json`, `config/tunables.json`: the score's spec, the acceptance numbers, the registry
- `docs/`: the project site

## Chapter 1: one photo to a 3D scene

Chapter 1's code is the [`chapter-1` release](https://github.com/addisonbath/AommA/releases/tag/chapter-1); its
rooms are on the project site's [results](https://addisonbath.github.io/AommA/results.html#ch1) stage by stage, and
its write-ups on the [write-ups page](https://addisonbath.github.io/AommA/). What it found:

- **Fitting the depth to the phone's LiDAR cut furniture placement error by a third,** median 0.23 m to 0.15 m,
  measured against Apple RoomPlan's scan of the room (16 shots of three rooms, the same models and items in both
  conditions). The camera's height came within 3 cm of ARKit's on 15 of 16 shots, up from 8.
- **The room's shell from RoomPlan, snapped to each shot's own LiDAR,** beat the photo-only shell in 95 of 96
  comparisons, on two independent draws.
- **A bookshelf's fit to its photo went from 0.40 to 0.79** once the cause was measured first: the books cut holes in
  its outline that capped even a perfect model at about 0.52. Furniture that holds things now treats such holes as
  its contents: the fit ignores them, and an image editor fills them before the model is generated. Five ways of
  handling the holes were compared on the same photo.
- **Generating at a lower resolution made image-to-3D 1.5 to 5 times faster** with no loss of fit beyond what
  seed-to-seed variation hides (eight objects, one seed each); repeated seeds showed which apparent differences were
  noise.
- **The automatic review loop rarely pays for itself:** of 12 fixes it made, 2 improved the fit, both on objects
  fitting below 0.6; none of the five on objects at 0.87 or better helped. So it was left out of the layout-first
  pipeline, and chapter 2 removed it.
- **Some ideas were measured and dropped:** 3D models for small
  items (no measurable gain over boxes and photo-textured sheets, at most of the GPU time), RoomPlan's object boxes as
  placement priors, a partition-first segmentation, and Depth Pro 2 in place of MoGe. Each missed a bar agreed
  before it ran.

## Conventions

- Z-up, metres, right-handed (Blender's native frame).
- One USD file per asset: default prim `/Asset`, pivot at bottom-centre.
- `scene.usda` only references assets and holds their poses, the camera and lights.
- `layout.json` (`aomma.layout.SceneLayout`) is the source of truth for poses.

## Glossary

Terms used across the code, the plans and the notes. Most belong to chapter 2: a scan in, an editable 3D twin out,
improved by a loop that keeps only changes that pass on measured data. Files under `lab/` (round records) and `loop/`
(the loop's ledger) stay in the private repository.

**Data and splits**

- **ARKitScenes**: Apple's public dataset of indoor scans (video, LiDAR depth, laser scans of the room). Our main
  source of rooms; Apple ships it in two folds, **Training** and **Validation**.
- **Venue**: one room in ARKitScenes (Apple's *visit*), scanned in one or more **videos**. A venue is the unit
  results are counted over: two inputs from the same room are not independent rooms.
- **Split**: which use a venue is put to, drawn once by seed and frozen. From Apple's Training fold: **dev** (the
  rooms we develop on and look at freely) and **train**. From its Validation fold: **val**, **test** and **reserve**.
- **Dev**: the development split; every change is judged on it first. 18 venues fetched; 16 built under the walk.
- **Set aside**: three venues (one train, two dev) whose every photo frame reaches only 25-29% of the walk's mesh,
  because of how Apple filtered the photos. A twin of them says little about the pipeline, so they are left out of
  every build under the walk; their draws stay frozen.
- **Val** (validation): 35 held-out venues that confirm a change after dev has accepted it. Seen by the harness only
  as aggregates; never looked at by an agent.
- **Test**: held-out venues scored only before a result is published, at most monthly. Never used to choose anything.
- **Reserve**: held-out venues kept back to replace val venues if val is ever used up or exposed.
- **Held out**: data no agent looks at while developing: no pictures, no per-venue numbers. Held-out data stays on
  the machine that holds it and is matched by name only.
- **Legacy held-out scans**: three rooms of our own (DiningScan, GuestroomScan, DiningNew) held out in chapter 1;
  no longer in use.
- **Shot**: one frame of a video used by a run. **Inputs** are 3 shots per video, spread along the walk from a seeded
  start and always given; **references** are frames held back that only judge the run. **Keyframes** are further
  frames a run is given, never within 0.5 m and 30 degrees of a reference. Every draw is made once and frozen.
- **Depth-only frames**: frames with LiDAR depth and no photo, where Apple's high-resolution set left the photo out.
  They fail against the laser on 21 of 28 train and dev venues (on pose or depth), so no run is given them.
  **Filtered moments** are references drawn from them: scored apart as a diagnostic, never used to accept a change.

**Runs and scores**

- **Condition**: what a run is given. **Walk**, what the rebuild builds under: one run per venue, given every photo
  frame of the walk with its LiDAR depth and pose, except 6 references and the frames near them. The references are
  chosen where the rest of the walk also sees what they see, so holding them back costs the run little
  (`data/walk.py`). **Dense** (3 inputs and 20 keyframes) and **dense+assoc** (dense, with more frames used only to
  match masks across views) came before it. **Photo** (one picture alone) and **depth** (one picture and its LiDAR
  depth) build one run per input shot: the one-photo pipeline, kept as chapter 2's stretch goal.
- **Run**: one build, in its own folder under `runs/`: under walk or dense a whole venue, under photo or depth one
  input shot. Every stage reads its inputs from the run's folder and writes its outputs there.
- **Fused cells**: the given frames' depth merged into one cloud of 2 cm cells in the room's world. The shell is
  built from them by geometry, and things are found in them.
- **Masks**: SAM 3.1's 2D outlines of the things in a frame, asked at points once per frame from the frame alone and
  kept in the capture's **SAM cache**, so a build asks SAM nothing. Only 1 given frame in 4 is asked and read, picked
  to spread the cameras' positions and directions.
- **Instance**: one thing found in the fused cells, from the masks lifted onto them; it becomes one object in the
  twin.
- **Box fit**: one upright box per instance, the smallest on the room's grid around its cells, with their extent cut
  at the 2nd and 98th percentiles so a few stray cells cannot stretch it (`stages/shape.py`).
- **Box layout** (`boxes.usda`): a photo or depth run's scene, the room's shell plus a box for every item. A dense
  run's scene is the twin (`twin.usda`).
- **Twin**: the 3D scene a run makes of the room, meant to be edited like the real one: the room's shell (floor,
  walls, ceiling) as flat planes, and each object in the room as one separate thing to select, move or replace, a
  stand-in, a replica or a substitute.
- **Stand-in**: an object's measured box: where it is and how big, from the sensors, claiming nothing about how it
  looks. What the twin is built from today.
- **Replica**: a 3D model made from this object's own photos and fitted to its stand-in's box. It looks like the
  object, but the sides no camera saw are invented.
- **Substitute**: a library model of the same kind of object, not this one: "a sofa", not your sofa.
- **Front**: the side an object is used from (a sofa's seat, a cabinet's doors), not the side facing a camera. A box
  has two or four possible headings; a replica or substitute needs the right one.
- **The form**: what a twin may hold: the shell's planes and one upright box per instance, nothing else
  (`scoring/form.py`). A change whose twin leaves the form on any venue is refused, whatever its scores.
- **End-to-end score**: the scene rendered at each reference view and compared with measured depth there, in cm of
  depth error, capped at 50 cm so one wild pixel cannot dominate (`capped_cm`). Defined in `specs/score.md`.
- **Seen score** (`capped_seen_cm`): the same, over only the pixels the run's given frames also saw, so a change
  cannot gain by guessing at what no sensor measured.
- **Object measure** (the object key): of the objects the inputs saw, the share the twin boxes as one thing each
  (recall), matched by place alone against Apple's exhaustive CA-1M boxes; precision beside it. An object is **seen**
  when the run's frames measured at least 30 of its cells, and **matched** when a box overlaps its CA-1M box by IoU
  0.25 or more. **Duplicates** and **merges** per matched object count extra boxes on one object and objects sharing
  one box. Objects lead what a change is judged on, with seen depth as a guardrail.
- **Venue built**: the share of ARKit's mesh of the whole walk within 5 cm of the twin, beside the share the run's
  frames allow (`scoring/venuebuilt.py`). Reported, not judged on: it falls as the twin gets truer, since wrong boxes
  also cover measured surface.
- **Structure tax**: the depth error the form itself costs: the right boxes in our shell scored against the fused
  cells they stand for. About 12 cm of seen depth on dev; it sets the depth guardrail's tolerance.
- **LiDAR and laser references**: the two measured depths a scene is scored against: the phone's LiDAR, and the
  laser scanner's depth Apple projected into the same frames. Acceptance needs a gain on both.
- **Failure group**: a share of the score's error by what is wrong and where, such as what the inputs saw with
  nothing built there, or boxes standing in front of what the sensors saw; `aomma loop-groups` ranks them.

**Comparing and noise**

- **Arm**: one set of runs built one way. Two arms at the same commit, differing in one switch, are compared paired
  by venue, input and view (`aomma e2e-compare`).
- **Noise pair**: the same commit built twice; what differs is chance, not code. With one model server and one
  asker, a rebuild repeats exactly or within a box or two.
- **Placebo**: a change that should change nothing, built as a real change is: each frame sent to SAM at JPEG quality
  94 instead of 95. What it moves is the knock-on noise a real change must clear (7 to 10 matched objects over 8 train
  rooms).
- **Exact paired test**: a count such as matched objects judged by swapping each venue's two arms every possible way,
  one-sided at 2.5% (`scoring/paired.py`); on few venues it is truer than a bootstrap, which can never draw a change
  no venue showed.
- **Guard**: a count that must not get worse for a change to be kept: duplicates and merges per matched object, and
  boxes on the room's structure.
- **MDE** (minimum detectable effect): the smallest true difference a comparison of that many venues would detect
  most of the time. Fewer venues, larger MDE.
- **Flip**: the VLM answering the same question differently between two builds, even at temperature 0. Rare, but
  each flip moves one input's score by several cm, so run-to-run noise comes in jumps, not a spread.
- **Floor**: the smallest gain on a score that counts as worth accepting (`config/protocol.json`): the gain val can
  confirm for a typical change, never below the run-to-run noise. 1.3 cm of seen depth under dense; once objects
  lead acceptance, the smallest object-recall gain the rebuild noise lets a comparison confirm.
- **Baseline**: the scores of today's defaults that changes are compared with.

**The rebuild**

- **The rebuild**: since 18 December, the pipeline rebuilt from its inputs up, one stage at a time (fuse, shell,
  masks, instances, box fit, meaning, twin), each kept only on its numbers.
- **Control**: the pipeline as it stood on 18 December, rebuilt on the walk and frozen. The baseline every rebuilt
  stage is compared with.
- **Accuracy, value, cost**: the three numbers each stage gets. Accuracy is its output against its own truth; value
  is the end measures against its simplest version and against its oracle; cost is wall seconds, GPU server seconds
  and model asks per venue.
- **Simplest version**: the plainest way to do a stage, such as no masks (geometry alone) or the smallest box on the
  room's grid. What a stage earns is what it gains over it.
- **Oracle**: a stage's truth put in its place in a copy of a built run, everything after it rebuilt by today's code
  (`references/oracles.py`). The truths: the laser for depth and the shell, CA-1M's boxes for masks, instances and
  boxes.
- **Oracle ladder**, **rung**: oracles one stage at a time, from the twin back, then all together; each is a rung.
  What each rung gains over the control is the **error budget**: how much each stage could still give.
- **Bench**: a stage judged on oracle inputs, so nothing upstream is wrong, such as box fit on true instances.

**The loop**

- **The loop**: the cycle that improves the pipeline: pick the costliest failure group, register a change, judge it
  on dev then val by fixed rules, audit a sample by eye. An agent decides only what to try.
- **Switch**: an on/off code change, off by default, registered in `switches.py`; a change is tried by turning its
  switch on in one arm. **Tunable**: a registered number whose value changes results.
- **Proposal**: one change the loop tries. Its **registration** (target, hypothesis, expected gain) is written once
  before it runs and never edited.
- **Attempt**: one build-and-judge of a proposal on dev. The **budget** is 2 attempts.
- **Confirming condition**: the condition a change must gain in to be accepted (dense now); any other is **guarded**
  (must not get worse).
- **Block**: a run of 3, 3, then 5 decided proposals. At a block's end val is re-measured with all its changes on.
- **Stop rule**: at a block's end, the loop stops if val kept less than half the gains dev showed, or got worse.
- **Audit**: the user's look, by eye, at a sample of the loop's decisions in the dashboard's Review tab.
- **Ledger**: `loop/ledger.jsonl`, the append-only record every loop decision is taken from.
- **Measure change**: any change to how a score, floor or rule measures; only the user makes one, judged on the
  baseline before and after.

**Machinery**

- **Round**: a planned set of steps (import, build, score, compare) run detached from a plan file,
  `aomma round lab/<plan>.toml`, pinned to one commit so its results say which code made them.
- **Pinned**: a round runs a checkout of the commit it started at, so later edits cannot change it mid-run.
- **The GPU machine**: the computer that runs the models (VLM, segmentation, depth, 3D). Builds on another machine
  send it their model work; **one asker at a time** on its VLM, since a second request in flight changes answers.
- **VLM**: the vision-language model (Qwen 4). For a scan it names each instance once, on views the geometry chose;
  in the one-photo pipeline it reads the photo (lists objects, names walls, answers checks).
- **Gate** (chapter 1): one stage's pass/fail check (pose, shell, items, layout, models) against a reference.

## Third-party models and data

AommA is a personal, non-commercial research project. It redistributes no model weights and no dataset files: the
code downloads each from its publisher, and each stays under its own terms, which bind whoever runs the code.
Several allow non-commercial use only.

| What | Used for | Licence |
| --- | --- | --- |
| [Qwen 4 35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | the vision-language model | Apache 2.0 |
| [SAM 3 and 3.1](https://github.com/facebookresearch/sam3) | masks of the things in a photo or frame | SAM License |
| [Mask2Former](https://github.com/facebookresearch/Mask2Former) (Swin-L, ADE20K panoptic) | labelled segments | MIT |
| [MoGe-2](https://github.com/microsoft/MoGe) | depth from one photo (the photo path) | CC BY-NC-SA 4.0, non-commercial |
| [FLUX.1 Fill [dev]](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) | filling hidden parts of a crop (chapter 1) | FLUX.1 [dev] Non-Commercial License |
| [FLUX.2 [klein] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | isolating an object, textures (chapter 1) | Apache 2.0 |
| [Qwen-Image 2.1](https://github.com/QwenLM/Qwen-Image-2.1) | image editing (chapter 1) | Qwen Research License, research use only |
| [Pixal3D](https://github.com/TencentARC/Pixal3D) | image to 3D model (chapter 1) | MIT; its DINOv3 encoder under Meta's DINOv3 License |
| [TRELLIS.2](https://huggingface.co/microsoft/TRELLIS.2-4B) | image to 3D model, compared (chapter 1) | MIT |
| [Hunyuan3D 2.1](https://huggingface.co/tencent/Hunyuan3D-2.1) | image to 3D model, compared (chapter 1) | Tencent Hunyuan Community License; not licensed in the EU, the UK or South Korea |
| [ARKitScenes](https://github.com/apple/ARKitScenes) | rooms to develop and test on, with laser scans | ARKitScenes licence, personal non-commercial use |
| [CA-1M](https://github.com/apple/ml-cubifyanything) | the object measure's boxes | CC BY-NC-ND 4.0, non-commercial, no derivatives |

This repository's own code is all rights reserved: published to be read, not licensed for reuse. The exception is
the four scripts that run inside Blender (`src/aomma/render/*_script.py`), which use its Python API and so are
GPL-3.0-or-later ([`LICENSES/`](LICENSES/GPL-3.0-or-later.txt)), as Blender asks of such scripts; the rest of the code only starts Blender as a separate program.

This project uses the SAM Materials (SAM 3 and 3.1), as the SAM License asks published research to acknowledge. No file
derived from CA-1M is published here; scores measured against its boxes are reported in the write-ups.

## About this repository

This public repository is a curated snapshot of a private one (about 830 commits so far), published with
`tools/publish.py`: code, tests, specs, the site and this README. Round records, plans and notes stay private. Each
publish is one commit; [`CHANGELOG.md`](CHANGELOG.md) says what each one added.
