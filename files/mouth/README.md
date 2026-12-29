# Mouth quality (lips and teeth), 28 Dec 2026

Scorer: `tools/mouth_score.py` (192 px crops at MediaPipe mouth corners in each video, DISTS / LPIPS vs the real crop).
LivePortrait reference: `tools/lp_render.py` (human base models, weights in /mnt/pasindu_drive/liveportrait_weights, research
use only, never redistributed). Training-side lip fix: `tools/prep_lipfix_train.py`; trainer options `--lipfix`,
`--live-teacher`, `--w-mouth` in `tools/train_realft.py`.

VAL mouth, mean of 4 HDTF VAL speakers + my_video2 (lower is better):

| arm | mouth DISTS | mouth LPIPS | mouth motion (amp) |
|---|---|---|---|
| GAGAvatar | 0.1850 | 0.1803 | 0.68 |
| r15 + lip fix (final) | 0.1735 | 0.1504 | 0.90 |
| r19a / r19b (stale teacher, bug) | 0.1732 / 0.1665 | 0.1531 / 0.1520 | 0.69 / 0.74 |
| r19c / r19d (live teacher) | 0.1724 / 0.1676 | 0.1526 / 0.1524 | 0.80 / 0.76 |
| r20a / r20b (lip critic 0.1 / 0.3) | 0.1540 / 0.1543 | 0.1491 / 0.1521 | 0.98 / 0.96 |
| LivePortrait | 0.1406 | 0.1314 | - |

All four fine-tunes failed the rule written beforehand (FINAL_PROTOCOL addenda z, z2). Final system unchanged.
Crops: `val_mouth_grid.jpg`, `val_mouth_r19_grid.jpg`, `val_mouth_r19cd_grid.jpg`.

r20a/r20b (lip-crop critic, after LivePortrait's D_lip) fail rule (a) on mouth LPIPS only (-0.9% / +1.1% vs r15 + lip fix,
3% needed) but gain mouth DISTS 11%, full mouth sharpness, and large realism gains on VAL (HDTF FID -42% vs GAGAvatar,
my_video2 FVD +19% -> -2% / -10%). Crops: `val_mouth_r20_grid.jpg`. Details: FINAL_PROTOCOL addendum z3.

## Final system from 28 Dec 19:10: r20a + lip fix

**Result of the r20a test pass (deviation), 28 Dec 19:10: r20a + lip fix ADOPTED as the final system** (labelled "r20a:
tested after failing its VAL rule"). Scoreboard on the first-pass sets (HDTF test + cross, test1), vs GAGAvatar:
ours_r15lf 20 wins / 2 losses / 3 level; ours_r20alf 21 / 1 / 3. Fewer losses, so it replaces r15 + lip fix by the rule written
at 16:38. Removed loss: test1 APD +19.7% -> +1.8% (level). Remaining loss: test1 FVD +33.8% -> +18.3%. Lost win: HDTF x-AED
-7.2% (WIN) -> -6.2% (level). Other changes: HDTF face DISTS/LPIPS -8.0/-19.6 -> -11.4/-20.8; HDTF FID -1.3% -> -29.7% (WIN);
HDTF FVD -1.9% -> -14.6% (level); test1 FID -1.5% -> -17.4%; test1 whole LPIPS -0.2 -> -5.0 (WIN); my_video FID +7.8% ->
-16.8%; matric_comparison FVD +15.6% -> +21.5% (worse; FID -13.6% -> -16.7%).
Mouth on 23 test clips (DISTS / LPIPS vs GAGAvatar): ours_r15lf -4.8% / -10.0%, ours_r20alf -14.1% / -9.4%; sharpness 0.53
-> 0.90 of real; mouth amplitude 0.88 -> 0.97. Eye amplitude fell 0.88 -> 0.77 (GAGAvatar 1.22, FLAME codes 0.72): not a
scoreboard score, recorded as a cost. Speed unchanged (same FastRefiner, 8.0 M params): 2.87x GAGAvatar on the RTX 4050.
Final system: r20a (/home/pasindu/lite_runs/realft/r20a/final.pt, sha1 178408d155c7) + sender lip retargeting.
VFHQ-Test second look for r20a (labelled, never used to choose) follows.

**VFHQ-Test second look for r20a + lip fix (labelled; VFHQ-Test already used 25 Dec, never used to choose), 28 Dec 20:00.**
Full board (HDTF, VFHQ, test1; 39 scores vs GAGAvatar): ours_r15lf 26 wins / 3 losses / 10 level; ours_r20alf 28 / 2 / 9.
VFHQ for r20alf: face DISTS -2.0 WIN (r15lf +0.3), face LPIPS -4.8 WIN (-3.6), FID -0.7 level (was +7.1 LOSS), FVD -19.9 WIN
(-4.5 level), SSIM -0.5 LOSS (new; r15lf -0.2 level), whole LPIPS -0.4 level, CSIM +1.8, AED -19.3, AKD -9.6 WIN, x-CSIM +7.0 WIN,
x-AED -2.8 level (was -4.9 WIN). Remaining losses: test1 FVD +18.3%, VFHQ SSIM -0.5%. Mouth on VFHQ (DISTS / LPIPS vs GAGAvatar):
r15lf +0.6% / -1.4% (both level), r20alf -4.9% / -2.3% (DISTS better). Mouth motion 0.93 -> 0.99; eye motion 0.87/0.88 -> 0.79/0.80
(GAGAvatar 1.06/1.10).

**Result of addendum (z4), 28 Dec 21:58: r21a and r21b FAIL on (c); the final system stays r20a + lip fix.** (phone (d) scores
were still computing when (c) had already failed; they are appended to the score files only.)
(a) passes by far: eye motion (mean of both eyes) r20alf 0.72, r20ale 0.75, **r21ale 0.96, r21ble 0.98** (GAGAvatar 1.20);
eye corr 0.80/0.81 -> 0.88/0.89 and 0.88/0.90. (b) passes: mouth DISTS / LPIPS vs GAGAvatar -16.7/-14.8 -> -17.4/-15.9 (r21a),
-17.2/-15.7 (r21b); mouth motion 0.98 -> 0.99. **(c) fails:** HDTF VAL face DISTS -13.8 -> -11.7 / -11.2 (2.1 / 2.6 points worse,
limit 1.0) and face LPIPS **-27.1 -> -13.6 / -13.8 (13.5 points worse)**; per clip LPIPS: ChrisVanHollen 0.0317 -> 0.0415,
Radio50 0.0270 -> 0.0345, Radio38 0.0321 -> 0.0370, AdamSchiff 0.0284 -> 0.0289.
Diagnosis (VAL renders only): not the scorer. Scored with r20a's own crop alignment, r21a is still 0.0409 on ChrisVanHollen;
a spatial LPIPS map puts 58% of the increase in the eye band and 25% in the brows/forehead, 5% in the mouth. The renders differ
from r20a by ~1 grey level on average, but the eyes and brows are visibly softer (r21_eyes_zoom). Likely cause: the eye target
is the real frame, and the rendered eyes sit 1-2 px off it, so LPIPS + L1 on the strip averages them into blur (the mouth term
alone did the same before the lip critic, r19).

(z4) remaining scores, finished 22:19 (verdict unchanged): HDTF VAL FVD 110.7 -> 108.0 / 106.1 and FID 23.9 -> 23.5 / 23.7
(r21a / r21b; both pass (c) on these). my_video2 (d): FVD -1.8% -> +1.0% / +2.6% vs GAGAvatar (r21a passes, r21b fails at 4.4
points), FID +8.2% -> +8.1% / +12.4% (r21b fails), whole LPIPS -1.3 -> -0.6 / -0.8 (pass); expression error AED -22.1% -> -27.4% /
-26.7% (better).

## Addendum (z5), 28 Dec 2026 21:59: sharper eyes, written before any r22 result

Two runs, each r21a (from r20a final.pt, r20a recipe, --w-eye 1.0 --eye-extra 2, 2000 steps) plus ONE change aimed at the eye
blur found in (z4):
- **r22a** `--w-gan-eye 0.1`: a second critic (same design as the lip critic: frozen VGG features, 3 small spectral-norm heads,
  hinge, shift/flip augmentation, 300-step warm-up) on the eye strips.
- **r22b** `--eye-shift 2`: per sample, the eye term uses the best of 9 target shifts (-2/0/+2 px in x and y), so a 1-2 px
  misplacement is not averaged into blur.
Same rule as (z4), against ours_r20alf (the final system) on the 5 VAL clips, scored with the sender lip and eye fix (arms
ours_r22ale, ours_r22ble). If both pass, the larger eye-motion gain; then the same single test pass and adoption rule as (z4).
Speed: same FastRefiner, unchanged.

**Result of addendum (z5), 29 Dec 00:00: r22a and r22b FAIL.** VAL, against ours_r20alf (the final system):

| rule | ours_r20alf | ours_r22ale (eye critic) | ours_r22ble (shift-tolerant eye term) |
|---|---|---|---|
| (a) eye motion, mean of both eyes (real = 1.00; GAGAvatar 1.20) | 0.72 | **0.97** pass | **0.97** pass |
| (a) eye correlation L/R | 0.80/0.81 | 0.87/0.90 pass | 0.87/0.89 pass |
| (b) mouth DISTS/LPIPS, % vs GAGAvatar | -16.7/-14.8 | -17.1/-15.7 pass | -17.4/-15.8 pass |
| (b) mouth motion | 0.98 | 0.97 pass | 1.00 pass |
| (c) HDTF VAL face DISTS, % vs GAGAvatar | -13.8 | -15.6 pass | -11.8 **fail** (2.0 pts) |
| (c) HDTF VAL face LPIPS, % vs GAGAvatar | -27.1 | -25.1 **fail** (2.0 pts, limit 1.0) | -14.9 **fail** (12.2 pts) |
| (c) HDTF VAL FVD / FID | 110.7 / 23.9 | 106.6 / **19.3** pass | 109.1 / 23.0 pass |
| (d) my_video2 FVD, % vs GAGAvatar | -1.8 | +1.8 **fail** (3.6 pts, limit 3) | -0.7 pass |
| (d) my_video2 FID, % vs GAGAvatar | +8.2 | +7.6 pass | +7.8 pass |
| (d) my_video2 whole-image LPIPS, % vs GAGAvatar | -1.3 | -2.5 pass | -0.6 pass |

- **The eye critic (r22a) removed most of r21's eye blur; the shift-tolerant term (r22b) did not.** Face LPIPS: r21a -13.6,
  r22b -14.9, r22a -25.1, r20a -27.1. Per clip, r22a's face LPIPS equals r20a's on AdamSchiff (0.0285) and Radio38
  (0.0326 vs 0.0323) and is about 5-6% worse on ChrisVanHollen (0.0336 vs 0.0316) and Radio50 (0.0285 vs 0.0272). Its face
  DISTS is better on 3 of 4 clips, and its HDTF VAL FID is the best of any model (19.3 against r20a's 23.9).
- r22a misses (c) LPIPS by 1.0 point and (d) phone FVD by 0.6 point (that clip's CI is about +-15%). By the rule written
  before the result, it is **not adopted**. The final system stays r20a + sender lip fix.
- The hypothesis "the blur is the 1-2 px misplacement averaged by the eye loss" (z4) is **not supported**: tolerating that
  shift (r22b) recovered almost nothing. A critic that rewards sharp eye texture did.

## Addendum (z6), 29 Dec 2026 00:04: last eye attempt, written before any r23 result

Two runs, each **r22a's recipe with ONE change** (r22a = r20a recipe from r20a final.pt, 2000 steps, --w-eye 1.0
--eye-extra 2 --w-gan-eye 0.1):
- **r23a** `--w-eye 0.5`: half the eye reconstruction weight (the term that blurs), keeping the eye critic at 0.1. r21a's
  eye gain (+0.24) is three times the +0.08 rule (a) needs, so there is room to give some back.
- **r23b** `--w-gan-eye 0.2`: twice the eye critic weight, keeping --w-eye 1.0.
Same rule as (z4)/(z5), against ours_r20alf on the 5 VAL clips, with the sender lip and eye fix (arms ours_r23ale,
ours_r23ble). If both pass, the larger eye-motion gain; then the same single test pass and adoption rule as (z4). **If both
fail, the eye work stops** (the user wants the model finalized) and the final system stays r20a + sender lip fix.
The runs wait for GPU memory (another user holds most of both cards at 00:04). Speed: same FastRefiner, unchanged.

**Result of addendum (z6), VAL done 29 Dec 03:33 (judged 08:38): r23a and r23b FAIL. The eye work stops; the final system
stays r20a + sender lip fix.** VAL, against ours_r20alf:

| rule | ours_r20alf | ours_r22ale (z5) | ours_r23ale (--w-eye 0.5) | ours_r23ble (--w-gan-eye 0.2) |
|---|---|---|---|---|
| (a) eye motion, mean of both eyes (real 1.00) | 0.72 | 0.97 | **0.99** pass | **1.00** pass |
| (a) eye correlation L/R | 0.80/0.81 | 0.87/0.90 | 0.87/0.89 pass | 0.88/0.90 pass |
| (b) mouth DISTS/LPIPS, % vs GAGAvatar | -16.7/-14.8 | -17.1/-15.7 | -16.9/-15.3 pass | -17.0/-15.3 pass |
| (b) mouth motion | 0.98 | 0.97 | 0.98 pass | 0.98 pass |
| (c) HDTF VAL face DISTS | -13.8 | -15.6 | -14.9 pass | -15.7 pass |
| (c) HDTF VAL face LPIPS (limit 1.0 pt) | -27.1 | -25.1 | -24.2 **fail** (2.9 pts) | -24.7 **fail** (2.4 pts) |
| (c) HDTF VAL FVD / FID | 110.7 / 23.9 | 106.6 / 19.3 | 107.1 / 19.2 pass | 102.4 / 19.0 pass |
| (d) my_video2 FVD, % vs GAGAvatar (limit 3 pts) | -1.8 | +1.8 | +1.5 **fail** (3.3 pts) | +3.9 **fail** (5.7 pts) |
| (d) my_video2 FID, % vs GAGAvatar | +8.2 | +7.6 | **+1.4** pass | +7.0 pass |
| (d) my_video2 whole-image LPIPS | -1.3 | -2.5 | -2.4 pass | -2.5 pass |

- **Neither knob recovers the face LPIPS.** Halving the eye reconstruction weight (r23a) left it at -24.2 (r22a -25.1);
  doubling the critic (r23b) gave -24.7. So the 2-3 point LPIPS cost comes with the eye critic itself, not with the
  strength of the eye term: the critic makes eye texture that DISTS, FID and FVD score as better and LPIPS (AlexNet) scores
  as worse.
- Every eye run since (z4) gives full-size blinks (0.97-1.00, against r20a's 0.72 and GAGAvatar's 1.20) and better
  DISTS, FID and HDTF FVD, at a cost of 2-3 points of HDTF face LPIPS and 3-6 points of phone FVD (that clip's CI is about
  +-15%). By the rules written before each result, none is adopted. Whether that trade is worth taking is the user's call,
  not a rule change made after seeing the numbers.
- r23a's my_video2 FID (+1.4%, level with GAGAvatar; every other model +7 to +8%) is one clip and is noted only.

## Addendum (z7), 29 Dec 2026 08:40: test pass for r23a by the user's decision, written before any r23a test result

**Deviation, decided by the user** ("run the full test pass on r23a", 29 Dec): r23a failed VAL rule (z6) on HDTF VAL face
LPIPS (2.9 points worse than r20a; limit 1.0) and my_video2 FVD (3.3 points; limit 3). The user chose to take the eye
trade-off (full-size blinks, better DISTS/FID/HDTF FVD) to the test sets anyway. Labelled as a deviation wherever quoted.
- Arm **ours_r23ale** = r23a final.pt (sha 1f6a593270b5) :anchor, with the sender lip fix (lipfix.npz) and eye fix
  (eyefix.npz from tools/eye_retarget.py, made now for every test bench; cross benches read the driver's clip).
- First pass, as for r20a: HDTF test (20) + cross (20), test1, my_video, matric_comparison; face, standard, cross, FVD/FID,
  mouth and eye probes. Then the labelled VFHQ-Test second look (49 clips + 49 cross), as was done for r20a.
- **Compared on the scoreboard against ours_r20alf (the final system): first pass 21 wins / 1 loss / 3 level; full board
  with VFHQ 28 / 2 / 9.** r23a replaces r20a only if the user still wants it once both boards are in. By the old (z4)
  adoption rule it would need no more losses and no fewer wins on the first pass. Speed: same FastRefiner, 13.05 ms P95
  = 2.87x GAGAvatar.

**Result of addendum (z7), test pass done 29 Dec 11:35 (written 12:50). Labelled deviation.** Scoreboard
(files/mouth/r23a_scoreboard.txt), against GAGAvatar:

| | ours_r20alf (final) | ours_r23ale |
|---|---|---|
| first pass (HDTF 20 + test1) | 22 wins / **1 loss** / 2 level | 20 wins / **0 losses** / 5 level |
| full board (+ VFHQ second look) | 29 / 2 / 8 | 26 / **1** / 12 |
| test1 FVD | +18.3 LOSS | **-4.1 level** |
| test1 face DISTS / LPIPS | -11.9 / -20.8 | **-16.6 / -26.9** |
| HDTF face DISTS / LPIPS | -11.4 / -20.8 | **-12.6 / -21.9** |
| VFHQ face DISTS / LPIPS | **-2.0 / -4.8** | -1.3 (level) / -3.6 |
| eye motion L/R, 23 test clips (real 1.00; GAGAvatar 1.22/1.21) | 0.77/0.73 | **1.03/1.01** |
| eye correlation L/R, 23 test clips | 0.88/0.86 | **0.92/0.91** |
| eye motion L/R, 49 VFHQ clips (GAGAvatar 1.06/1.10) | 0.79/0.80 | **0.91/0.93** |
| mouth DISTS/LPIPS, 23 test clips, % vs GAGAvatar | -14.1/-9.4 | -14.4/-9.7 |

- r20a's counts moved from 21/1/3 and 28/2/9 to 22/1/2 and 29/2/8 because one borderline score (HDTF x-AED -6.2) has a CI
  edge at 0 and fell on the other side in the newest bootstrap ([-12.9, +0.1] then [-12.8, -0.2]). Same renders.
- **r23a's lost wins** are three narrow ones that became level, never losses: HDTF SSIM (+0.7 for both), HDTF x-AED (-5.6
  vs -6.2), VFHQ face DISTS (-1.3 vs -2.0). **Its removed loss** is test1 FVD. The remaining loss (VFHQ SSIM -0.6) is
  shared with r20a.
- **Off the board, the two other phone test clips go the other way on video realism:** my_video FVD r23a +21.5%
  [+11.9, +29.6] (a loss; r20a +2.1%, level), matric_comparison FVD r23a +16.7% vs r20a +21.5% (both losses). Face LPIPS
  on my_video -18.8 vs -12.6 (r23a better), on matric_comparison -11.1 vs -14.3 (r20a better). FID wins on both for both
  models (r20a by 3-4 points more). Counting FVD over all five realistic sets, each model has 2 losses.
- By the old (z4) adoption rule (no more losses, no fewer wins on the first pass) r23a is short by 2 wins. By the
  scoreboard's own target (loss count) it is ahead (1 vs 2). Appearance is about even overall; the clear difference is the
  eyes. Decision left to the user.

## Final system from 29 Dec 2026 12:57: r23a + sender lip fix + sender eye fix (user's decision)

**The user chose r23a as the final model** ("use r23a as the final model", 29 Dec, after the (z7) test pass above).
Labelled as a deviation: r23a failed its VAL rule (z6) and is 2 wins short of the old (z4) adoption rule; it has fewer
scoreboard losses (1 vs 2) and full-size blinks.

- Checkpoint: /home/pasindu/lite_runs/realft/r23a/final.pt (sha1 1f6a593270b5, read-only). Wide5 FastRefiner (8.0M) on
  the full GAGAvatar splat, with :anchor. Trained 2000 steps from r20a final.pt with r20a's recipe plus
  --w-eye 0.5 --eye-extra 2 --w-gan-eye 0.1 (eye L1 + LPIPS-VGG term and a lip-critic-style eye critic).
- Sender side, per frame: tools/lip_retarget.py (lipfix.npz jaw_delta) and tools/eye_retarget.py (eyefix.npz exp_delta).
  render.py arm: --refiner ours_r23ale=<ckpt>:anchor --lipfix ours_r23ale --eyefix ours_r23ale.
- Speed: same network as r15/r20a, so the 28 Dec RTX 4050 measurement holds: P95 13.05 ms = 2.87x GAGAvatar (rule 2.7x).
- Scoreboard vs GAGAvatar (files/mouth/r23a_scoreboard.txt): 26 wins / 1 loss (VFHQ SSIM -0.6) / 12 level over HDTF,
  VFHQ (second look) and test1. Off the board, FVD loses on my_video (+21.5%) and matric_comparison (+16.7%).
- Not yet in the live call app: the lip and eye fixes run offline on recorded video only.
