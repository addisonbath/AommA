# Spec: the end-to-end score (chapter 2, step 2)

The one number every change is first judged by. Written to be implemented twice, by different agents, from this
text alone: the two implementations must pass the fixtures below, then agree on real data (see "Agreement"), before
either is trusted. Where this text and an implementation disagree, the text is right until the text is changed, and
changing it is a measure change.

## What it measures

How far the run's scene is from the room, seen from views the run was never given. For each reference view (a
held-back frame), the run's scene is rendered at that view's pose and intrinsics, and its depth compared with the
reference depth measured there. Missing surfaces count, wrong surfaces count, and nothing else does.

Scored two ways on the same views: over the **whole view** (how complete the twin is: what no input showed counts as
missing) and over the pixels **an input saw** (how well the run rebuilt what it was given). A reference is chosen for
being apart from the inputs, not for sharing their view, so both are needed: the first alone would mostly measure how
much of the room the inputs happened to show.

## Inputs, per reference view

- `rendered`: the run's scene depth at the view, metres along the camera's axis, `inf` where the scene has no
  surface. Rendered at twice the grid's size each way and reduced by the median of each 2x2 block, ignoring `inf`
  unless all four are `inf`.
- `reference`: measured depth on the grid, metres along the camera's axis.
- `valid`: where `reference` is trusted. Two references, scored separately, never mixed:
  - **lidar**: the frame's LiDAR (`lowres_depth`, 256x192), valid where ARKit's confidence is 2 (sure) and the depth
    is finite and above 0. Grid: the LiDAR map's own.
  - **laser** (ARKitScenes only): `highres_depth`, the laser mesh projected into the frame (1920x1440), valid where
    above 0. Grid: 480x360, each cell the median of its 4x4 block's valid values, valid where at least half the
    block (8 of 16) is valid.
  - **cloud** (ARKitScenes only, filtered moments only; see below): the venue's laser scans registered by us to the
    ARKit track and projected into the view (`arkitscenes.cloud_reference`), each cell the nearest point landing in
    it, cells showing through a nearer surface dropped. Valid where finite and above 0. Grid: 480x360 (360x480 for a
    portrait view). Not served for a venue flagged in `datasets/arkitscenes/cloud-flagged.json`.

## Filtered moments (a diagnostic, never acceptance)

ARKitScenes' high-resolution set kept a `wide` frame only where laser and LiDAR agreed, so whole moments of each walk
have no `wide` frame and no reference view is drawn there. A **filtered moment** is a LiDAR frame with no `wide` frame
within 0.5 s. Each video gets, beside its references, `filtered` reference views drawn from these frames by the same
rule (apart from the inputs, farthest-first, after the references, so the inputs and references are unchanged). They
have pose, intrinsics (`lowres_wide_intrinsics`) and depth but no photo, so are never inputs.

They are scored as above against two references, named apart so they are never pooled with the headline and never
match an acceptance score: **filtered-lidar** (the frame's LiDAR, as `lidar`) and **filtered-cloud** (`cloud`). Where a
view has no cloud reference, its filtered-cloud row is reported unscored. Reported beside the headline as what our
device's LiDAR cannot grade.

## Seen by an input

`seen[p]`, for a valid pixel `p` of a view's grid: the point at `p`'s centre and its reference depth (unprojected with
the view's intrinsics scaled to the grid) is seen by at least one of the run's input shots (the shots that run was given, not every input of its venue). A point is seen by an input
when it projects inside the input's image in front of it, at depth `d`, and the input's LiDAR there is within
`SEEN_WITHIN = 0.05` m of `d`. The input's LiDAR at an image point is the bilinear blend of the four nearest LiDAR
pixel centres (the image scaled onto the LiDAR map, pixel centres at half-integers), taken only where all four are
sure (confidence 2); otherwise there is none and the point is not seen by that input.

## Per view

With `CAP = 0.50` m (a surface half a metre off is as wrong as a missing one):

- `error[p] = min(|rendered[p] - reference[p]|, CAP)` for each valid pixel `p`; `CAP` where `rendered[p]` is `inf`.
- **`capped_cm`** = mean of `error` over valid pixels, in centimetres. The whole-view headline: how far the scene is
  from the whole room, an unbuilt pixel counting as `CAP`. It measures what one shot can reach as much as how well it
  was built, so acceptance does not lead on it (below).
- `coverage` = share of valid pixels where `rendered` is finite.
- `covered_median_cm` = median of `|rendered - reference|` over valid pixels where `rendered` is finite, in
  centimetres (uncapped; `null` where there are none).
- A view with fewer than `MIN_VALID = 500` valid pixels is not scored and is reported as such.
- **The seen variant:** the same three values over the pixels both valid and `seen` (`capped_seen_cm`,
  `coverage_seen`, `covered_median_seen_cm`), and `seen_share` = seen pixels / valid pixels. Under `MIN_VALID` seen
  pixels, the seen variant is not scored for that view; the whole-view values still are, and so is `seen_share`,
  which says why the seen variant is missing (0: the input never looked this way). With no input shot there is no
  seen variant at all, and `seen_share` is null.
- **Which leads.** Acceptance and the input ladder's single-shot rungs lead on the seen variant (`capped_seen_cm`):
  a pixel no input saw cannot be built from a measurement, so scoring it rewards a guess. The whole view is reported
  beside it, with `coverage`, and guards against building less (`config/protocol.json`, its reasons).

## Per venue

A venue's score is the mean of its scored views' `capped_cm` (each view counts once, whatever its pixel count). Where a venue has several runs (one per input shot), its views are every (run, reference view) pair. A
venue with no scored view has no score and is reported, never dropped silently. The same for `coverage` and
`covered_median_cm` (the median's mean over views), and for the seen variant over the views where it is scored.

## Comparing two arms

Two arms (before and after a change) are compared only on the same venues, the same reference views and the same
input selection; anything else is an error, not a smaller comparison.

- `difference[v] = after[v] - before[v]` per venue (negative is better).
- **Mean difference** = mean over venues.
- **Interval**: percentile bootstrap over venues, `B = 10000` resamples of the venues with replacement, seeded; the
  2.5th and 97.5th percentiles of the resampled means (one-sided 80%: the 80th percentile, for val). Never over views
  or pixels: views of one room share walls, dropout and tracking error.
- Reported with the number of venues, and each reference (lidar, laser) and each variant (whole, seen) apart.
- **MDE** (minimum detectable effect) = 2.80 x the standard deviation of the resampled means: the true difference
  this many venues would put outside a two-sided 95% interval 80% of the time. Meaningful on a noise pair (the same
  code built twice), where it sets what dev's size can detect.

## Fixtures (both implementations must give these exactly, to 1e-6)

Each on a 40x30 grid (40 across, 30 down).

1. **Off by 10 cm.** `reference` = 2.0 everywhere, all valid; `rendered` = 2.1 everywhere. `capped_cm` = 10,
   `coverage` = 1, `covered_median_cm` = 10.
2. **Half missing.** As 1, but `rendered` = `inf` in the left 20 columns. `capped_cm` = (10 + 50) / 2 = 30,
   `coverage` = 0.5, `covered_median_cm` = 10.
3. **Validity and cap.** `reference` = 3.0; `valid` only in rows 0-14 (600 pixels); `rendered` = 4.0 everywhere
   (1 m off, capped). `capped_cm` = 50, `coverage` = 1, `covered_median_cm` = 100.
4. **Too few valid.** As 3 but `valid` only in row 0 (40 pixels): not scored.
5. **Venues and the interval.** Venue A has views of `capped_cm` 10 and 30 (score 20); venue B one view of 40.
   Arm after: A 15, B 30. Differences -5 and -10; mean difference -7.5. With every resample drawn from {-5, -10},
   the interval lies within [-10, -5] whatever the seed.
6. **2x2 reduction.** A render at 2x size whose block holds (2.0, 2.2, inf, 2.4) reduces to 2.2; a block of four
   `inf` reduces to `inf`.
7. **Seen variant.** As fixture 2, with `seen` true in the top 15 rows only (600 pixels): `capped_seen_cm` = 30,
   `coverage_seen` = 0.5, `seen_share` = 0.5. With `seen` true in row 0 only (40 pixels): the seen variant is not
   scored, `seen_share` = 40 / 1200, the whole-view values are as fixture 2.
8. **Cloud validity.** `cloud` = 2.0 everywhere but `inf` in the left 20 columns; `rendered` = 2.1 everywhere.
   Valid pixels 600; `capped_cm` = 10, `coverage` = 1, `covered_median_cm` = 10.

## Agreement between the two implementations

On the same runs and references: every per-view value within 0.01 cm (`capped_cm`, `covered_median_cm`) and 1e-4
(`coverage`), the same views scored and not scored, and each comparison's mean difference within 0.01 cm. Intervals
come from seeded resampling that may differ between implementations: their ends within 5% of the interval's width.
A disagreement is investigated, not averaged.

## Reported with every score

The code commit, the references' identity (which frames, which reference), the number of venues and views scored and
not scored, and the frames left out because ARKitScenes' high-resolution set filtered them
(`arkitscenes.frame_inventory`): the headline is graded where LiDAR and laser agreed, and says so; the filtered
moments' scores are reported apart.
