# Spec: the loop's protocol (chapter 2)

The rules an agent's change to the pipeline is accepted or rejected by. They were written and committed before the
loop's first block, so no rule can be chosen after seeing what it would let through. The numbers, each with its
reason, are in `config/protocol.json`; the fixed constants are named below where the code holds them. Where this text
and the code disagree, the text is right until it is changed, and changing it is a **measure change**: decided by the
user, judged on the baseline before and after, and recorded in the ledger. An agent decides only what to try.

## Splits, and who sees what

- **The unit is the room** (ARKitScenes' `visit_id`). Pictures of one room share walls, dropout and tracking errors
  and fail together, so every interval is bootstrapped by room, never pooled over pictures.
- **Splits were drawn by seeded code before any room was opened** (`datasets/arkitscenes/splits.json`): train and dev
  from Apple's Training fold; val 35, test 34 and a reserve of 34 from its Validation fold. Which frames of a room are
  inputs and which are held back as reference views is frozen with them; changing either is a measure change.
- **What an agent reads:** dev in full; val only in aggregate (one number per score, its interval, the verdict);
  test, the reserve and chapter 1's legacy held-out rooms nowhere. The ledger, the digest and the failure groups
  refuse to name a held-out room. Held-out rooms are built only on the scoring machine, and the tools that copy data
  between machines refuse them by name, without opening them.
- **Our own scans** (a different phone from ARKitScenes' iPad) are reported beside every result, and gate only once
  there are 3 rooms (`ours_gate_from`): a gate on one room would be chapter 1's fitting again.

## The score and the conditions

- Every change is judged by the end-to-end score (`specs/score.md`), on ARKitScenes' rooms (`accept_source`), on the
  pixels an input saw against both the LiDAR and the laser (`accept_on`). The whole view is a guard: no score of the
  accepting source may get worse, so a change cannot gain on seen pixels by building less of the room.
- **Dense confirms, nothing is guarded** (the user, 10 December, when the loop restarted on the 3D-first pipeline;
  `loop/loopledger.py`, `GUARDS`). Each change is built once per dev room from the room's 3 inputs and 20 drawn
  keyframes (`dense`), scored on its twin, and must gain there; only dense goes on to val. A change to the dense
  stages touches the one-photo pipeline only through the box code they share (`proxy`, `square`, `support`), and a
  break there would show at chapter 2's photo stretch goal; the failure groups say which stages a change touches.
  Block 1 confirmed on depth and guarded photo, each change built in both: its records keep that meaning.
- **The confirming condition** may change at a block boundary only, recorded before the next block starts, never per
  change and never after seeing a change's val numbers; so may the guard, the user's decision and a measure change.

## A proposal

- **Failure groups** (`scoring/failures.py`): the score's error split by what is wrong and where, ranked by what each
  costs over dev. The agent chooses a group to work on.
- **Registered before its first run** (`loop/proposals.py`): the target group and its cost, the hypothesis, the score
  it expects to move and by how much, and the switch it adds. Written once and hashed into the ledger; every later step
  refuses a registration whose hash differs, so an expectation cannot be rewritten after a result.
- **Its cost, measured** (the user, 10 December): what the change adds to every iteration, per venue, its build and
  its score, and the scene's size, measured on copies of the block's dev baseline runs (`tools/proposal_cost.py`)
  before it is registered; registration refuses without it. Every accepted change stays in every later build, so the
  loop weighs what it costs beside what it gains. Each dev verdict records how long its attempt took.
- **Behind a switch, off by default,** on its own branch. The arm is the same commit with the switch on, so the switch
  is all that differs, and the block's baseline runs are reused. An arm is refused if anything a build reads has
  changed on dev since the baseline (`loop/baseline.py`).
- **A branch may not change what judges it.** An attempt's round runs at the branch's commit, so its comparison, the
  form check inside it and its verdict are the branch's own code. An attempt or a val round is refused if the branch,
  since it left dev, changed the scorers, references or judges, the loop's code (but its switch list), the round
  runner, what a run is given and the splits, the protocol's numbers, the ledger or this spec
  (`loop.harness.JUDGE_PATHS`).
- **Two attempts** (`BUDGET`), then accepted, rejected or abandoned. Every attempt is recorded, abandoned ones too. A
  comeback is a new registration naming the one it revives.
- **The budget's own check**, once 4 changes have been accepted on a second attempt: if their median val-to-dev gain
  ratio is under half that of changes accepted on their first, the budget falls to one attempt. A rule, not a
  judgement.

## Acceptance of one change

- **On dev** (`loop/acceptance.py`): on each score in `accept_on`, the paired gain's 95% interval lies wholly on the
  side of a gain and its mean is at least the floor; no other score of the accepting source has its interval wholly
  on the side of a loss with a mean loss of at least the smallest loss refused; and a guarded condition, where there
  is one, is not worse beyond its interval, by the same measure.
- **The twin's form, on dev and val** (`specs/score.md`, "The twin's form"; the user, 10 December): a change whose
  twin is out of form on any venue is refused, whatever its scores. A baseline out of form is reported, not judged.
  On val only the count of venues out of form is kept, never which.
- **The smallest loss refused** (`smallest_loss_cm`, 0.10 cm): val's noise in the confirming condition, the
  smallest fall the block's end counts as real, so dev refuses no loss that nothing later could confirm. A sure loss
  under it is printed with the verdict. Block 1 used 0.15 cm, val's noise on depth; dense's was set from its noise
  pair. One number on every score, whole view and seen alike: a guard scaled to the gain would be a measure change.
- **VLM flips cannot enter a dense comparison** (the user, 10 December; `vlm/replay.py`). qwen4 at temperature 0 now
  and then answers the same prompt and image differently. A model sees only its request, so a reply that differs on
  the same request is not the change's doing. Under dense, every build the loop compares with a baseline (an attempt,
  a val confirm, a block's end) reuses the baseline run's recorded reply to each question asked the same way (model,
  options, prompt, schema and image's bytes) and asks the model only what the change altered. No venue is left out.
  Block 1, with three one-photo inputs a venue, left an input whose first difference between the arms was such a
  reply out of both arms instead (`loop/flips.py`, `LEAVE_OUT`): under dense an input is a whole venue, and a flip in
  one of its 35 or so questions must not throw it out. The noise pair is measured both ways: two fresh builds (the
  flips' size) and a build replaying the first (the noise a comparison carries).
- **The floor** (`floors_cm`, 1.3 cm on both seen scores): the smallest gain val can confirm for a typical change,
  1.68 times the room-to-room spread of real changes' effects on dev over the square root of val's rooms with a seen
  score, and never below val's run-to-run noise. Block 1's 1.36 cm rested on one-photo runs, each room averaging its 3
  inputs; dense's uses the same spread (4.5 cm, the only one measured from real changes) over val's 35 venues, until a
  block has real dense changes to measure it from. The floor refuses small gains after they are paid for; working on
  the largest failure groups first is the proposer's choice, not the floor's. A number not yet set makes every verdict "undecided" rather than letting a change through, and a block
  does not open while a number it reads is unset (`loop/acceptance.py`, `unset`).
- **On val,** only after dev accepts and in the confirming condition only: the one-sided 80% interval lies on the side
  of a gain. Not "keeps half its dev gain": a change that just clears dev's bar has, by selection, a dev gain inflated
  by noise, so a real change often keeps well under half of it. The half is asked of a block, where that luck averages
  out.

## Blocks and the stop rule

- **Pace** (`block_days`, 7): a block starts at most a week after the last one started; the harness refuses sooner.
  A closed block's start does not count (the user, 10 December): its pipeline was replaced, so nothing it tried is
  kept, and the next block is the loop's start again.
  A block of three costs up to about 50 h of machine time (a dev attempt 4 h 38 min on the dry run, a val confirm
  about as long), and the week leaves room for other work and for the user's reading.

- **Blocks of 3, 3, then 5 decided proposals** (`loop/blocks.py`, `SIZES`). Which rooms are in each split is frozen for
  a block.
- **At a block's end,** val is re-measured with the block's accepted changes on, in every condition the block builds.
  - **The guard,** where the confirming condition has one (block 1's photo; dense has none): no worse, by a one-sided interval, than at the block's start and than at the loop's
    start, so losses under the noise cannot pile up over blocks. A failure is traced on dev by turning the block's
    changes off one at a time, the cause reverted, and val re-measured once.
  - **The stop rule:** the loop stops if val gained less than half the block's summed dev gains (`RATIO`), or ended
    lower than the block's start by more than val's own noise (`val_noise_cm`, per condition: depth 0.15 cm; dense 0.10 cm, about one flip on one venue, since a build replaying
    the baseline's replies scores exactly the baseline). Inside that noise, a
    block of 3 re-measures once and stops only if it repeats. When it stops, the acceptance rule is fixed before
    anything else is tried.
- **Closing a block when its pipeline is replaced,** or when the user judges it not worth running on the pipeline
  as it stands (block 2, 10 December: large known defects first) (the user's decision only): `aomma loop-block-close --reason`
  records it in the ledger, with no verdict. Refused while any of the block's proposals has no outcome. Its records
  stay; nothing it accepted is merged; the code it measured may then change on dev. The next block starts the loop
  afresh (`loop_start`): new baselines from the new pipeline, and any guard measured from them, not from the
  old pipeline's start.
- **Re-setting the ratio,** a measure change: not before 15 audit-passed and 5 audit-failed changes. Then the largest
  value that at least 80% of audit-passed changes clear and that at least half of audit-failed changes fail. Never
  below a quarter without the user's decision.

## Merging

Accepting does not merge. At a block's boundary, the user runs `aomma loop-merge` once per change dev and val accepted;
it turns the switch on by default in one commit and records the merge. Merging mid-block would change dev under the
block's baseline.

## The audit

- **The draw** (`loop/auditdraw.py`), seeded by a seed fixed before any proposal existed: every accepted change until 5
  have passed, then 1 in 5, and at least one a week; rejected and abandoned changes 1 in 3 for the first 10, then 1 in
  10.
- **Three dev rooms per audited change,** drawn by seed, at least one from the change's target group: a shell fix
  shown only on rooms that pass either way looks fine whether it works or not.
- **Paired pages** (`loop/audit.py`, the dashboard's Review tab): the same views before and after, side by side, the
  inputs the change moved most first, those moved over 5 cm marked. The verdict per room is better, worse, or can't
  see a difference.
- **Two "worse" of three reopens** an accepted change. With one, a change that helps most rooms but not all would be
  reopened about half the time (one bad room in five: 1 - 0.8^3 = 0.49), which trains rubber-stamping. A reopened
  change counts against its block.
- **Wrong rejections are recorded:** a rejected change judged better on 2 of 3 is recorded, never reopened (the eye
  never overrides the harness). Two of them trigger a review of the score itself, as a measure change: a rule too
  strict fails silently otherwise.
- **The visibility check:** if 2 of the first 5 audited changes are "can't see a difference" on inputs moved over
  5 cm, the score and the eye disagree, and the harness proposes a session to measure what the eye can see before the
  floor is kept.

## Val and test wear out

- **Test is scored immediately before each publish of chapter 2's results,** at most monthly, and the published number
  is that score, dated. No choosing between test runs; a number from a test older than the current block says so.
- **Val is retired** to dev and replaced from the reserve if, at those scorings, test kept under half of val's gain
  since the last publish, and only when val's gain is at least 3 times the floor (below that the gap is noise).
- **Val grows** only when the user confirms it, recorded before the next block: the harness proposes it when
  dev-accepted changes start expecting gains under 1.5 cm, or when 2 changes dev accepted fail on val. New rooms come
  from Training's unused train rooms, never the reserve; the floor is recomputed and val's noise measured again.

## The record

Every step above is an entry in an append-only ledger (`loop/loopledger.py`): registrations, attempts, verdicts,
audits, merges, block ends and measure changes. Every count the rules depend on is computed from it by code, never by
an agent's reading. A weekly digest (`loop/digest.py`) is written from the ledger alone: what was decided, what waits
for the user, and how the failure groups moved.

## Outside the loop

Some changes the loop cannot judge by design: a change whose worth is repeatability (asking the vision model three
times and taking the majority cuts its rare flipped answers, but moves the mean by under a tenth of the floor), gains
each too small to confirm, rare severe failures with a small mean cost, and what the score does not measure. These are
the user's decisions, made outside the loop and recorded as decisions, never slipped in as a proposal.
