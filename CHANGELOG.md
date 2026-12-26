# Changelog

Each entry is one publish of this repository: a curated snapshot of the private development repository
(`tools/publish.py`), so each is one commit here.

## The tests on Linux (26 December 2026)

- The public repo's tests and lint run on Ubuntu in place of macOS, whose GitHub runners were short; the suite needs
  no Mac. One test's scratch git repo now carries its own identity, which Linux requires; the code is unchanged.

## Two tests made safe on a slow machine (26 December 2026)

- The stage timer's test and the two-server masks test depended on timing and failed on GitHub's runner; the code is
  unchanged.

## Chapter 2: the pipeline rebuilt from its inputs up, stage by stage (December 2026)

- The walk (`data/walk.py`): a run is given every photo frame of its venue's walk but 6 references, chosen where the
  rest of the walk also sees what they see, in place of 3 inputs and 20 keyframes (a median 33% of the walk's mesh
  covered, against 63% for every frame). SAM's masks asked once per frame from the frame alone and kept per capture
  (`stages/samcache.py`), so builds ask SAM nothing. Three venues whose photos reach under 30% of their walk are set
  aside.
- My scans' 10 Hz stream (`data/stream.py`) unpacked once into upright frames and read as views; on a scan with a
  stream, the walk draws its references from the stream's frames, its keyframes left out. On OfficeD's scan the
  stream's poses hold: fused whole, its floor band and wall layer widen by less than the 0.5 cm line (0.46 and
  0.19 cm).
- The rebuild: each stage measured for accuracy against its own truth, value against its simplest version and its
  oracle, and cost; the pipeline as it stood frozen as the control and rebuilt on the walk (object recall 30.1% and a
  mean seen depth error of 17.9 cm against the laser, on the 21 annotated train and dev rooms).
- Oracles (`references/oracles.py`, `aomma oracle`): truth put in place of one stage of a built run. The ladder's
  error budget: box fit and instances hold most of what is left to win, the shell and the names almost none.
- Box fit (`stages/shape.py`) is now the smallest box on the room's grid with its cells' extent cut at the 2nd and
  98th percentiles: the one step of four that beat the simplest version, judged on true instances and then on the
  control's own. Fuse measured against the laser and kept as it was.
- Masks: SAM's against none (geometry alone keys 34 of 1,056 objects, SAM's 333), true masks and true instances.
  Kept, and read, and asked, for 1 frame in 4 picked farthest-first by camera pose
  (`stages.instances.MASK_FRAMES_EVERY`, `MASK_FRAMES_BY_POSE`; `frames_to_read`, which `aomma sam-cache` shares): as
  many objects for a quarter of SAM's time.
- The shell (`stages/fusedshell.py`): today's code against its simplest version (every wall line kept), with no
  names so every strip left over is boxed. Walls are now built over their full measured height
  (`stages.fusedshell.WALLS_FULL_HEIGHT`), not a band 15 cm in from floor and ceiling: on dev 3.7 cm better seen depth
  and 36 fewer boxes on the room's structure than the simplest. Today's four refusals earn objects, not depth.
- The measure: the exact paired test over venues (`scoring/paired.py`); a placebo for the noise a change knocks on;
  the object key's corrections and its duplicates and merges per matched object; the venue built
  (`scoring/venuebuilt.py`); every arm's model answers checked to come from one model (`aomma vlm-check`).
- Each venue stage's wall and CPU seconds recorded in the run; the instance stage 12 times faster with its output
  byte for byte the same.
- A Claude Code CLI backend for the VLM, used to test Opus 5.5 as a namer (no better than Qwen 4); nothing billed.
- Results, chapter 2: the rebuild as a story. Where the error is (the oracle ladder), the masks' worth against
  their GPU time, the shell's paired test against its rule, and OfficeA (a dev room) built a week apart; no test
  result yet. `tools/snapshot.py` keeps a per-venue run as its oblique view (`dashboard.venue.draw_oblique`), plan and
  twin, and the site's 3D viewer colours a twin by part.
- The README's glossary covers the rebuild's terms; chapter 2's "Where it stands" is updated to 22 December.

## Chapter 2: the twin end to end, the form as a rule, objects measured (December 2026)

- The pipeline from the whole walk (`pipeline/venue.py`, `aomma venue-twin`): one run per room given its 3 inputs and
  20 photo frames; fused depth, a shell from geometry (`stages/fusedshell.py`), things found once in 3D
  (`stages/instances.py`), named once by the vision model on views the geometry chose, an upright box each
  (`stages/shape.py`), the twin as shell plus boxes (`stages/twin.py`). On the 10 train rooms it beats the shell
  alone by 2.45 cm against the laser.
- Block 2 on that pipeline, closed after the audit reopened both accepted changes: they gained on depth by turning
  objects into loose cells. The twin's form is now checked (`scoring/form.py`, `aomma twin-form`): shell planes and
  one box per thing; a change out of form on any room is refused.
- An object measure against Apple's CA-1M boxes (`scoring/objectkey.py`, `aomma object-key`): recall of the objects
  the inputs saw, matched by place; reported until it agrees with my eye on blind pairs, drawn and judged in the
  dashboard's Review tab (`loop/agreement.py`).
- Things from SAM 3.1's masks linked across views (`stages/masks.py`), and pieces no mask covered joined to the group
  they touch: both on by default. Train-room recall 14.4% to 22.1%.
- The score reports the share of pixels built at the depth cap beside each capped mean.
- A write-up, "When depth wasn't enough": block 2's changes won on depth by giving up the twin's form; the structure
  tax showed depth can't reliably tell the right boxes from ours; objects now lead, depth guards.
- The README lists every third-party model and dataset with its licence. This repository's code is all rights
  reserved; the four scripts that run inside Blender are GPL-3.0-or-later (`LICENSES/`).
- Code cites only what is published: the last references to private chapter-1 plans removed.

## Chapter 2: a phone scan to an editable twin, improved by an agent loop (December 2026)

- The code moves to chapter 2: a phone scan's frames, LiDAR depth, poses and mesh read through one input contract,
  for our own scans and Apple's ARKitScenes alike, with its rooms split by room and frozen before any was opened.
- Our ARKitScenes records (`datasets/arkitscenes/`): the frozen splits, shot roles and audit flags. Apple's own
  files are not redistributed; the code downloads them from Apple and checks them against recorded checksums.
- The end-to-end score (`specs/score.md`): the twin rendered at views the run never got and compared with the LiDAR
  and a laser scanner's depth, implemented twice from one spec (`scoring/endtoend.py`, `scoring/score2.py`) and
  agreeing on every value.
- The loop's protocol written out as a spec (`specs/loop-protocol.md`), fixed before its first block.
- The loop's rules as code with tests, in `loop/`: paired comparisons bootstrapped by room, the acceptance rule and
  its numbers (`acceptance.py`, `config/protocol.json`), registered proposals and an append-only ledger
  (`proposals.py`, `loopledger.py`), blocks and the stop rule (`blocks.py`), and a registry of every switch and
  tunable the loop may change (`switches.py`, `tunables.py`, `config/tunables.json`); failure groups in
  `scoring/failures.py`.
- The code laid out by purpose: `cli.py` is the entry point only (82 lines, from 3,879), each command group's
  arguments and handler are in `commands/`, building a run stage by stage is in `pipeline/`, and the modules are
  grouped into packages (`data/`, `scoring/`, `loop/`, `ops/`, `vlm/`, `judges/`, `references/`, `dashboard/`).
- The loop's dry run, a change that does nothing taken through the whole chain, and the two rules it brought: the
  vision model's flipped answers are left out of dev's verdict, and a guard refuses a loss only at or above the
  held-out rooms' noise (0.15 cm). `tools/flip_review.py` lists every flip between two builds for review.
- Block 1 started on 8 December, at most one block a week; its first proposal, by a local Qwen model, registered
  nothing.
- CI: the tests and ruff on every push, with a badge in the README; the quick start says what each part needs.
- Three write-ups on the pivot: what broke, how the new plan was decided, and chapter 2's plan; and two on how it is
  built: the harness both chapters run on, and the open models it runs (none billed).
- Dropped from chapter 1: RoomPlan as an input, the review loop inside the pipeline, and the experiment agent.

## Chapter 1: one photo to a 3D scene, final (December 2026)

- The photo pipeline as frozen on 4 December 2026, tagged `chapter-1`, with one fix: `aomma large` failed with an
  UnboundLocalError (a name made local by another branch of the command dispatcher). Unused imports and variables
  removed.

## Shell work (2 December 2026)

- Walls from depth confirmed by the vision model, piece by piece; a gate of their own for built-ins; rounds run on a
  second machine.

## First public version (29 November 2026)

- One photo of a room to a 3D USD scene, with the project site: rooms stage by stage, and write-ups.
