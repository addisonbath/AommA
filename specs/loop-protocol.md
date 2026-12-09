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

## The score and the two conditions

- Every change is judged by the end-to-end score (`specs/score.md`), on ARKitScenes' rooms (`accept_source`), on the
  pixels an input saw against both the LiDAR and the laser (`accept_on`). The whole view is a guard: no score of the
  accepting source may get worse, so a change cannot gain on seen pixels by building less of the room.
- **Depth confirms, photo is guarded.** Each change is built from the scan with depth, which must gain, and from the
  photo alone, which must not lose. Only depth goes on to val. The user may swap the confirming condition at a block
  boundary, recorded before the next block starts, never per change and never after seeing a change's val numbers.

## A proposal

- **Failure groups** (`scoring/failures.py`): the score's error split by what is wrong and where, ranked by what each
  costs over dev. The agent chooses a group to work on.
- **Registered before its first run** (`loop/proposals.py`): the target group and its cost, the hypothesis, the score
  it expects to move and by how much, and the switch it adds. Written once and hashed into the ledger; every later step
  refuses a registration whose hash differs, so an expectation cannot be rewritten after a result.
- **Behind a switch, off by default,** on its own branch. The arm is the same commit with the switch on, so the switch
  is all that differs, and the block's baseline runs are reused. An arm is refused if anything a build reads has
  changed on dev since the baseline (`loop/baseline.py`).
- **Two attempts** (`BUDGET`), then accepted, rejected or abandoned. Every attempt is recorded, abandoned ones too. A
  comeback is a new registration naming the one it revives.
- **The budget's own check**, once 4 changes have been accepted on a second attempt: if their median val-to-dev gain
  ratio is under half that of changes accepted on their first, the budget falls to one attempt. A rule, not a
  judgement.

## Acceptance of one change

- **On dev** (`loop/acceptance.py`): on each score in `accept_on`, the paired gain's 95% interval lies wholly on the
  side of a gain and its mean is at least the floor; no other score of the accepting source has its interval wholly
  on the side of a loss with a mean loss of at least the smallest loss refused; and the guarded condition is not worse
  beyond its one-sided interval, by the same measure.
- **The smallest loss refused** (`smallest_loss_cm`, 0.15 cm on every guarded score): val's noise on depth, the
  smallest fall the block's end counts as real, so dev refuses no loss that nothing later could confirm. A sure loss
  under it is printed with the verdict; three a block can add up to about 0.45 cm, which the block's end guards.
- **VLM flips are left out of dev's verdict** (`loop/flips.py`). qwen4 at temperature 0 now and then answers the same
  prompt and image differently, and one flipped answer changes a whole input; a change that did nothing moved 8 of 54
  depth inputs and failed a guard on that alone. A model sees only its prompt and image, so such a reply is not the
  change's doing: an input whose first difference between the arms is one is left out of both arms, and the rest is
  judged. On the dry run every score then compared at exactly 0. An input whose first difference is a prompt or image
  is the change at work and stays. The full comparison is judged too and recorded beside, so the rule can be undone
  from the ledger. Val is judged on every input: it is held out, and its noise is allowed for at the block's end.
- **The floor** (`floors_cm`, 1.36 cm on both seen scores): the smallest gain val can confirm for a typical change,
  1.68 times the room-to-room spread of real changes' effects on dev over the square root of val's rooms with a seen
  score, and never below val's run-to-run noise. A number not yet set makes every verdict "undecided" rather than
  letting a change through.
- **On val,** only after dev accepts and in the confirming condition only: the one-sided 80% interval lies on the side
  of a gain. Not "keeps half its dev gain": a change that just clears dev's bar has, by selection, a dev gain inflated
  by noise, so a real change often keeps well under half of it. The half is asked of a block, where that luck averages
  out.

## Blocks and the stop rule

- **Pace** (`block_days`, 7): a block starts at most a week after the last one started; the harness refuses sooner.
  A block of three costs up to about 50 h of machine time (a dev attempt 4 h 38 min on the dry run, a val confirm
  about as long), and the week leaves room for other work and for the user's reading.

- **Blocks of 3, 3, then 5 decided proposals** (`loop/blocks.py`, `SIZES`). Which rooms are in each split is frozen for
  a block.
- **At a block's end,** val is re-measured with the block's accepted changes on, in both conditions.
  - **The photo guard:** photo no worse, by a one-sided interval, than at the block's start and than at the loop's
    start, so losses under the noise cannot pile up over blocks. A failure is traced on dev by turning the block's
    changes off one at a time, the cause reverted, and val re-measured once.
  - **The stop rule:** the loop stops if val gained less than half the block's summed dev gains (`RATIO`), or ended
    lower than the block's start by more than val's own noise (`val_noise_cm`, depth 0.15 cm). Inside that noise, a
    block of 3 re-measures once and stops only if it repeats. When it stops, the acceptance rule is fixed before
    anything else is tried.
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
