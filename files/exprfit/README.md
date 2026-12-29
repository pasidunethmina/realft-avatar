# Expression fit (29 Dec 2026)

## Addendum (z8), 29 Dec 2026 14:50: expression fit to the sender's landmarks, written before any result

The user (29 Dec): the 3D avatar is good and the eyes are fine, but lip motion and facial expressions lose detail
compared with LivePortrait in a live call. Cause, as read so far: the receiver gets FLAME codes from 52 MediaPipe
blendshapes (ArkitToFlame v3d), which drop lip shape and much of the expression; the lip fix restored one number.
**Change (no training, same network and speed):** `tools/expr_fit.py` fits FLAME expression (100) + jaw pitch to the
sender's 68 MediaPipe landmarks per frame, relative to the enrolment photo (mouth, brows, nose base, chin follow the
landmarks; eyes are held where the current codes put them; prior = the current codes incl. the eye fix, lam 1 mm^2).
It replaces the lip fix for that arm. Reduced FLAME checked against the full model to 1e-5 mm. Arm `ours_r23axf`.
**Validation only** (4 HDTF VAL speakers + my_video2), against the final system `ours_r23ale`; also `gagavatar_xf`
(GAGAvatar given the same fit) and LivePortrait (matted) for reference. **Adopted for a test pass only if ALL hold:**
(a) mouth DISTS and mouth LPIPS (mouth_score, mean of 5) both no worse, and at least one better by >= 2%;
(b) AKD and AED (std_score; HDTF VAL and my_video2) both better;
(c) face DISTS and LPIPS vs GAGAvatar (HDTF VAL) each no more than 1 point worse than ours_r23ale's;
(d) VAL FVD (HDTF VAL and my_video2) no more than 3 points worse than ours_r23ale's;
(e) eye motion unchanged: lip_probe eye amplitude within 0.05 of ours_r23ale's (mean of 5).
If it passes: the test pass, then live use. If it fails on (a) only: a refiner trained on fitted codes is next.

### Verdict (z8), judged 29 Dec 2026 17:26: FAILS on (e) only

Validation (4 HDTF VAL speakers + my_video2), `ours_r23axf` (fit) against `ours_r23ale` (final system):

| rule | ours_r23ale | ours_r23axf | |
|---|---|---|---|
| (a) mouth DISTS / LPIPS (mean of 5) | 0.1536 / 0.1482 | 0.1508 / 0.1435 (-1.8% / -3.2%) | pass |
| (b) AED / AKD, HDTF VAL | 0.1565 / 4.07 | 0.1417 / 3.66 | pass |
| (b) AED / AKD, my_video2 | 0.0981 / 4.09 | 0.0930 / 3.95 | pass |
| (c) face DISTS / LPIPS vs GAGAvatar, HDTF VAL | -14.9% / -24.2% | -17.7% / -27.4% | pass |
| (d) FVD vs GAGAvatar, HDTF VAL / my_video2 | -22.0% / +1.5% | -28.8% / -14.9% | pass |
| (e) eye amplitude, left / right (mean of 5) | 1.041 / 0.943 | 1.085 / 1.005 (+0.045 / +0.062) | **FAIL** |

- The eye change is systematic: both eyes open wider in all 5 clips. Most likely the brow targets pull the eyelids.
- **Not in the rule, recorded anyway:** FID vs GAGAvatar on my_video2 got worse, +6.4% [+4.5, +8.7] against +1.4%
  for the final system. That is a single-frame realism LOSS on that clip. On HDTF VAL it improved (-56.7% vs -53.4%).
- Lip motion: follows the real lips more closely (corr 0.88 -> 0.92) but opens less (amp 0.98 -> 0.89).
- GAGAvatar given the same fit (`gagavatar_xf`): mouth DISTS / LPIPS -10.3% / -21.3% vs plain GAGAvatar, AED -28%.
  The missing lip shape in the driving signal was a real bottleneck for both models.

**Correction (refutes the 28 Dec claim "LivePortrait stays well ahead on the mouth"):** that claim (mouth DISTS 0.1406,
LPIPS 0.1314) used LivePortrait renders that kept the real background, while every other arm and the scored real
frames had it blacked out; the mouth crop on my_video2 includes background. With LivePortrait matted by the same
segmenter (`lp_render.py --matte`), its mouth is 0.1528 / 0.1448: level with ours (0.1536 / 0.1482), slightly
behind the fit (0.1508 / 0.1435). LivePortrait still leads on lip-follow (corr 0.96), AED/AKD and FVD.

## Addendum (z9), 29 Dec 2026 17:26: eyes held firmer, written before any result

**One change from `ours_r23axf`:** the weight of the 12 eyelid landmarks held at the prior goes 1.0 -> 10
(`expr_fit.py --w-eyes 10`, output `exprfit_e10.npz`). Arm `ours_r23axe`. Same 5 validation clips.
**Adopted for a test pass only if ALL hold, against `ours_r23ale` in the same scoring run:**
(a)-(e) exactly as in (z8), plus
(f) FID vs GAGAvatar (HDTF VAL and my_video2) each no more than 3 points worse than ours_r23ale's.
(f) is added after seeing `ours_r23axf` fail it on my_video2 (+5.0 points); it only makes the rule stricter.
If it passes: the test pass (HDTF test, cross, phone test clips, VFHQ second look), then live use.
If it fails: report to the user with the options; no further variants without asking.

### Verdict (z9), judged 29 Dec 2026 17:41: FAILS on (e); rest of the scoring stopped

lip_probe (mean of 5): eye amplitude left / right 1.089 / 1.011 against ours_r23ale's 1.041 / 0.943 (+0.049 / +0.068),
no better than ours_r23axf (1.085 / 1.005). Mouth corr 0.919, amp 0.892 (same as ours_r23axf). The remaining scores
were not needed and the chain was stopped.

**Why holding the eyelids harder could not work (measured 29 Dec 2026 17:41, `eye_geom.py` in the scratchpad):** in the FLAME
geometry the first fit already keeps the eyelid motion of the current codes: eyelid-opening std, fit / prior,
0.98-1.00 on my_video2, Radio50 and AdamSchiff, correlation 0.994-1.000, mean shift at most 0.16 mm
(w_eyes 10: 0.99-1.01, at most 0.07 mm). So the wider eye motion the probe sees on the rendered frames does not come
from the 3D eyelids. Most likely cause: the brows now follow the sender's brows, and the refiner (or the probe's
MediaPipe reading of the rendered eye) responds to brow motion next to the eye. Note: measured against the real eyes,
ours_r23axf is not further off in total (|amp - 1|: left 0.04 -> 0.09, right 0.06 -> 0.01), but it is a change, and
the rule asked for none.

## Addendum (z10), 29 Dec 2026 17:41: brows left as today, written before any result

**One change from `ours_r23axf`:** the brow landmarks get weight 0 (`expr_fit.py --w-brow 0`, output
`exprfit_b0.npz`): brows stay where the current codes put them; mouth, chin and nose base still follow the sender.
Arm `ours_r23axb`. Same 5 validation clips, same rule as (z9): (a)-(e) of (z8) plus (f), against `ours_r23ale` in
the same scoring run. If (e) fails again, the cause is not the brows; report to the user. If it passes: the test pass,
then live use.

### Verdict (z10), judged 29 Dec 2026 19:01: PASSES (narrowly on (f))

`ours_r23axb` (fit, brows left as today) against `ours_r23ale`, same scoring run:

| rule | ours_r23ale | ours_r23axb | |
|---|---|---|---|
| (a) mouth DISTS / LPIPS (mean of 5) | 0.1536 / 0.1482 | 0.1507 / 0.1436 (-1.9% / -3.1%) | pass |
| (b) AED / AKD, HDTF VAL | 0.1565 / 4.07 | 0.1410 / 3.69 | pass |
| (b) AED / AKD, my_video2 | 0.0981 / 4.09 | 0.0947 / 4.01 | pass |
| (c) face DISTS / LPIPS vs GAGAvatar, HDTF VAL | -14.9% / -24.2% | -18.8% / -28.1% | pass |
| (d) FVD vs GAGAvatar, HDTF VAL / my_video2 | -22.0% / +1.5% | -28.7% / -14.0% | pass |
| (e) eye amplitude, left / right | 1.041 / 0.943 | 1.045 / 0.952 (+0.004 / +0.009) | pass |
| (f) FID vs GAGAvatar, HDTF VAL / my_video2 | -53.4% / +1.4% | -55.9% / +4.2% (2.8 points worse; limit 3) | pass, narrowly |

- The brows were the cause of the eye change: with them left to the current codes, eye motion is unchanged.
- On my_video2, FID vs GAGAvatar is now a narrow LOSS (+4.2% [+2.2, +6.6]; the final system is level at +1.4%).
- The mouth is a little softer than the final system's (sharpness vs real 1.04 -> 0.91; GAGAvatar 0.75, LivePortrait
  0.46). Lip-follow corr 0.88 -> 0.92, mouth opening amp 0.98 -> 0.90.

## Addendum (z11), 29 Dec 2026 19:01: test pass of the brows-as-today fit, written before any result

`expr_fit.py` gained a cross-reenactment mode (written now, before any test result): the motion is the driver's
frame minus the driver's own photo (frame 0 of the driver's clip), both aligned to this person's photo, so the
driver's face shape is not copied (checked on BobCasey__BrianSchatz: 100/100 frames, mouth residual 0.68 mm).
Arm `ours_r23axb` = r23a + eye fix + fit (`--eyefix --w-brow 0`), on HDTF test (20), cross (20), the three phone
test clips and the labelled VFHQ second look (49 + 49 cross). **It replaces `ours_r23ale` as the final system only
if ALL hold:**
(1) scoreboard (HDTF, VFHQ 2nd look, test1): no more LOSSes than ours_r23ale (1);
(2) mouth DISTS and LPIPS (mouth_score; HDTF test + phone clips, and VFHQ) each no worse than ours_r23ale's;
(3) eye amplitude (lip_probe, mean over the test clips) within 0.05 of ours_r23ale's, each eye;
(4) FVD on my_video and matric_comparison no more than 3 points worse than ours_r23ale's.
**Speed:** the fit runs on the receiver's CPU at about 2.6 ms per frame on the server. Before live use it must fit
the 2.7x budget on the RTX 4050 laptop (render + fit P95 at most ~13.9 ms; r23a alone is 13.05 ms), so it will be
made faster (GPU, or a coarse-to-fine jaw search) and measured with the kit.

### Fit speed for live use (29 Dec 2026 19:06)

The per-frame cost was reading the precomputed tables (51 jaw candidates x 100 x 204, float64, ~20 MB), not
arithmetic: an exact rewrite as stacked GEMVs ran at the same 2.7 ms. `ExprFit.prepare_fast()` / `.fast()` keep the
same maths but drop zero-weight rows (brows, jaw line), stack the candidates and use float32 tables.
`expr_fit.py --check-fast` (one server core, shared machine): same jaw on 100% of frames, max expression difference
1.3e-5, **0.94-1.13 ms median** (exact 2.9-3.2 ms) on my_video2, Radio50 and BobCasey__BrianSchatz (cross).
Still about 1 ms of receiver CPU: r23a's 13.05 ms + 1 ms would exceed the 13.9 ms budget if run in sequence, so live
use will run these GEMVs on the GPU next to the render (tables ~7 MB) or overlap them with the previous frame's
render, and the laptop kit will measure it.

### (z11) one VFHQ clip fixed during the test pass (29 Dec 2026, 20:10)

MediaPipe in VIDEO mode found no face on frame 0 of `Clip_G0DGRma_p48_P0_C0_F11208-11383`, so the fit skipped that clip
and its cross pair (driver = that clip), and their renders failed. `tools/expr_fit.py` now falls back to IMAGE mode on
`ref.png` (the same frame) when frame 0 is missed. Both were fitted (50/50 and 49/49 frames; mouth residual 2.4 / 2.6 mm,
higher than the usual 0.7-1 mm on this hard clip) and rendered at 20:10. The VFHQ scores that ran before the render had
excluded the clip for every arm (paired, so not biased); `xb_vfhq49.sh` re-runs them with all 49 clips after the chain
ends. No other clip or setting changed.

### (z11) verdict, 29 Dec 2026 22:15: FAILS (1), (2) and (4). `ours_r23ale` stays the final system.

Test pass of `ours_r23axb` (r23a + eye fix + fit, brows as today) on HDTF test 20, cross 20, the three phone test
clips and the labelled VFHQ second look (49 + 49 cross; one VFHQ clip needed the frame-0 fallback, see
`files/exprfit/README.md`). Logs: `files/exprfit/xb_test_chain.log`, `xb_test_scoreboard.txt`, `xb_test_mouth.txt`,
`xb_vfhq_mouth.txt`, `xb_test_probe.txt`, `xb_vfhq_probe.txt`, `files/realvid/*_fvd_xb.txt`.

| rule | ours_r23ale (final) | ours_r23axb | |
|---|---|---|---|
| (1) scoreboard LOSSes (39 scores) | 1 (VFHQ SSIM) | **2** (VFHQ SSIM, VFHQ x-AED +8.3%) | FAIL |
| (2) mouth DISTS / LPIPS, HDTF test + phones (23 clips) | 0.1400 / 0.1347 | 0.1424 / 0.1363 | FAIL |
| (2) mouth DISTS / LPIPS, VFHQ (49) | 0.1981 / 0.2244 | 0.1992 / 0.2249 | FAIL |
| (3) eye amplitude L / R (23 clips) | 1.03 / 1.01 | 1.02 / 1.00 | pass |
| (4) FVD my_video | 196.7 (+21.5% vs GAGAvatar) | 160.7 (-0.8%) | pass |
| (4) FVD matric_comparison | 181.2 (+16.7%) | 194.3 (+25.1%) | FAIL (+13 FVD, +8.4 points) |

What it does better (real, but not enough): face DISTS/LPIPS vs GAGAvatar on HDTF -14.7/-24.7% (final -12.6/-21.9),
test1 -19.6/-29.5% (final -16.6/-26.9); AED and AKD lower on all three sets (e.g. test1 AED -49.4% vs -45.3%).
What it does worse: video realism (HDTF FVD -0.5% vs GAGAvatar, final -15.3%, both not shown), cross-reenactment
expression (x-AED HDTF +7.7% ns, VFHQ +8.3% LOSS; final -5.6 / -3.0), and the mouth: lip-follow 0.90 vs 0.91,
opening amplitude 0.89 vs 0.98 (VFHQ 0.77 vs 0.99), mouth sharpness 0.82 vs 0.93 of real.

**The validation result did not hold.** On the 5 validation clips the fit's mouth was better (0.1507/0.1436 vs
0.1536/0.1482) and its FVD better; on the 23 test clips its mouth is slightly worse and its FVD is worse on HDTF and
matric_comparison. Five clips were too few to pick this up.

One measured lead, not tested: the fitted codes jitter more than the codes they replace (mean |second difference| of
the 100 expression codes 1.23x on matric_comparison, 1.12x on my_video; jaw 1.3-1.7x), which fits the FVD drop and
the softer mouth. Temporal smoothing of the fit is the obvious next step, but it is a new variant and would need the
user's go-ahead (and new clips for a clean test, since these sets are now used for it).
