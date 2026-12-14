# AommA

[![tests](https://github.com/addisonbath/AommA/actions/workflows/ci.yml/badge.svg)](https://github.com/addisonbath/AommA/actions/workflows/ci.yml)

AommA turns a phone scan of a room into an editable 3D twin, and is a working testbed for a harder question: how to
let an AI agent improve a pipeline without letting it fool itself.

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

Every model the pipeline calls runs locally on open weights: Qwen 4 reads the photo, SAM 3 segments, MoGe estimates
depth, Pixal3D generates objects and FLUX.2 klein edits images. Each was chosen against alternatives on the same
inputs and a measure written down first (a 125B preview and a coding-tuned model both lost to smaller general ones).
Across every run kept, tens of thousands of model calls are recorded and none was billed; a Claude backend, capped at
50,000 tokens a run, has never been needed. Development uses Claude Code on a flat subscription.
[Open models, measured](https://addisonbath.github.io/AommA/writeups/open-models.html) has the comparisons.

## My role

I am the only person on the project. I decide what it is for and how it is judged; AI agents write most of the code
within that. Here are a few of the key decisions I have made.

- **The evaluation.** Held-out rooms, bars agreed before fixes, a change to a measure judged as a decision of its
  own, noise floors from repeat builds, an end-to-end score on every round: the habits that caught chapter 1's
  overfitting, and the protocol chapter 2's loop runs under (block sizes, intervals, the half-the-gain stop rule, the
  audit's sampling, the held-out set's size). The plan was to set the smallest gain worth accepting by eye; I can't
  judge depth reliably below about 5 cm on one twin, and that limit is per twin, not on a mean over rooms. So the
  floor is the smallest gain the held-out rooms can confirm (1.3 cm), and the audit checks on real changes whether
  what the score accepts is visible. The audit did its job in block 2: it reopened both accepted changes.
- **The calls that changed the project.** Holding rooms out before I needed them; "build only what is measured" (no
  scale from standard heights, no floor placed out of view); dropping RoomPlan; the pivot itself; scoring on the
  pixels an input actually saw; after block 2, the twin's form as a checked rule and objects ahead of depth.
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
checked rule, and objects, measured against Apple's CA-1M boxes, are to lead what a change is accepted on, once that
measure agrees with my eye on blind pairs. Before the loop runs again, its large known faults are being fixed by hand:
SAM's masks and a grow rule raised object recall on the train rooms from 14.4% to 22.1%; duplicate boxes are next.
What is built and what comes next, kept current with each publish:
[where it stands](https://addisonbath.github.io/AommA/writeups/chapter2.html#where-it-stands).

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
uv run pytest                                     # about 690 tests, about 15 seconds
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
- `src/aomma/pipeline/`: building a run stage by stage (shell, large and small items, box layout, models, poses)
- `src/aomma/stages/`: the stages' algorithms (survey, shell, wall confirm, large and small items, labels, boxes, pose)
- `src/aomma/data/capture.py`: the scan contract and `inputs`, the only way a run gets capture data, by its condition
- `src/aomma/data/arkitscenes.py`: ARKitScenes as development and held-out data: splits, frames turned upright, laser
  references
- `src/aomma/scoring/endtoend.py`, `score2.py`: the end-to-end score, twice; paired comparisons and the MDE;
  `failures.py`, its failure groups
- `src/aomma/loop/`: the loop's rules and ledger (`acceptance`, `loopledger`, `proposals`, `blocks`), the harness its
  commands run (`harness`), the audit and its draw (`audit`, `auditdraw`), the digest (`digest`), and everything it
  may change, registered with its reason (`switches`, `tunables`)
- `loop/`: the loop's record: the ledger, each proposal's registration, the weekly digests
- `src/aomma/ops/`: rounds, the second machine, mirroring, the GPU queue; `vlm/`: recorded asks, one asker at a time
- `src/aomma/judges/`, `references/`: chapter 1's gate judges and the references they read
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
- **Dev**: the development split; every change is judged on it first. 18 venues fetched so far.
- **Val** (validation): 35 held-out venues that confirm a change after dev has accepted it. Seen by the harness only
  as aggregates; never looked at by an agent.
- **Test**: held-out venues scored only before a result is published, at most monthly. Never used to choose anything.
- **Reserve**: held-out venues kept back to replace val venues if val is ever used up or exposed.
- **Held out**: data no agent looks at while developing: no pictures, no per-venue numbers. Held-out data stays on
  the machine that holds it and is matched by name only.
- **Legacy held-out scans**: three rooms of our own (DiningScan, GuestroomScan, DiningNew) held out in chapter 1;
  no longer in use.
- **Shot**: one frame of a video used by a run. **Inputs** are the shots a run is given (3 per video); **references**
  are other shots, standing apart from the inputs, that only judge it.
- **Filtered moments**: extra reference views from frames Apple's high-resolution set left out; a diagnostic, never
  used to accept a change.

**Runs and scores**

- **Condition**: what a run is given with its input shot: **photo** (the picture alone) or **depth** (the picture and
  the phone's LiDAR depth). Depth is what a LiDAR phone's scan provides; photo is the harder case.
- **Run**: one input shot built into a scene, in its own folder under `runs/`. A **staged build** stops at the box
  layout, before 3D models.
- **Box layout** (`boxes.usda`): the scene as the room's shell plus a box for every item. It is what the score
  renders; the dashboard's 3D viewer shows it too.
- **Twin**: the 3D scene a run makes of the room, meant to be edited like the real one.
- **End-to-end score**: the scene rendered at each reference view and compared with measured depth there, in cm of
  depth error, capped so one wild pixel cannot dominate (`capped_cm`). Defined in `specs/score.md`.
- **Seen score** (`capped_seen_cm`): the same, over only the pixels the input shot also saw. Acceptance leads on it,
  so a change cannot gain by guessing at what no sensor measured.
- **LiDAR and laser references**: the two measured depths a scene is scored against: the phone's LiDAR, and the
  laser scanner's depth Apple projected into the same frames. Acceptance needs a gain on both.
- **Failure group**: a share of the score's error by what is wrong and where, such as **unbuilt** (no part built
  where something is) or **floor/behind** (the floor placed behind where it is); `aomma loop-groups` ranks them.

**Comparing and noise**

- **Arm**: one set of runs built one way. Two arms at the same commit, differing in one switch, are compared paired
  by venue, input and view (`aomma e2e-compare`).
- **Noise pair**: the same commit built twice; what differs is chance, not code.
- **MDE** (minimum detectable effect): the smallest true difference a comparison of that many venues would detect
  most of the time. Fewer venues, larger MDE.
- **Flip**: the VLM answering the same question differently between two builds, even at temperature 0. Rare, but
  each flip moves one input's score by several cm, so run-to-run noise comes in jumps, not a spread.
- **Floor**: the smallest gain on a score that counts as worth accepting (`config/protocol.json`): the gain val can
  confirm for a typical change, never below the run-to-run noise.
- **Baseline**: the scores of today's defaults that changes are compared with.

**The loop**

- **The loop**: the cycle that improves the pipeline: pick the costliest failure group, register a change, judge it
  on dev then val by fixed rules, audit a sample by eye. An agent decides only what to try.
- **Switch**: an on/off code change, off by default, registered in `switches.py`; a change is tried by turning its
  switch on in one arm. **Tunable**: a registered number whose value changes results.
- **Proposal**: one change the loop tries. Its **registration** (target, hypothesis, expected gain) is written once
  before it runs and never edited.
- **Attempt**: one build-and-judge of a proposal on dev. The **budget** is 2 attempts.
- **Confirming condition**: the condition a change must gain in to be accepted (depth to start); the other is
  **guarded** (must not get worse).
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
- **VLM**: the vision-language model that reads the photo (lists objects, names walls, answers checks).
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

This public repository is a curated snapshot of a private one (570 commits so far), published with
`tools/publish.py`: code, tests, specs, the site and this README. Round records, plans and notes stay private. Each
publish is one commit; [`CHANGELOG.md`](CHANGELOG.md) says what each one added.
