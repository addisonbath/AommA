# Changelog

Each entry is one publish of this repository: a curated snapshot of the private development repository
(`tools/publish.py`), so each is one commit here.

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
