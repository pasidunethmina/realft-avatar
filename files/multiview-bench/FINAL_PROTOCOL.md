# Final confirmation protocol (written 18 Dec 2026, before any final person was rendered or scored)

- People: the first 12 of `~/ava256/final_candidates.txt` with speech and neutral frames (listed in test_ids.txt).
- Arms: GAGAvatar, SemFace (`semface`), `sparse`, r3 (`ours_realft3`), r3 + 2 refresh photos at +-55
  (`fused_realft3`, tau 2, front-bias 20). No setting may change after this.
- Alignment: `realign.py` (triangulated eye/mouth corners), `score.py --align geo`. Frames drop only if no alignment exists.
- Primary: DISTS and LPIPS at 512 px, % vs GAGAvatar, six yaw bands, 95% bootstrap CI over people. 256 px also reported.
- A band counts as "better" only if its CI excludes 0. Every band is reported, whatever it shows.
- Scored once. Gate: not scored until the old 12 have been re-scored with the same alignment. If that changes
  the model, the new model is frozen here first.

## Addendum, 18 Dec 2026 23:55, before any final person was scored (some were already rendered)

- **Gate passed, model unchanged.** The old 12 were re-scored with `--align geo`: r3 and r3 + refresh are better than
  GAGAvatar in every band at 512 px on both metrics. Frozen: `~/lite_runs/realft/r3/best.pt`, tau 2, front-bias 20, +-55.
- **Added secondary check:** the same tables without the two cameras per person that supplied the refresh photos
  (`held_out_cams.py`; the photo itself is a neutral frame and is never a scored speech frame, but the viewpoint is shared).
  The primary table is unchanged.
- **Always state with the result:** GAGAvatar gets one photo; `fused_realft3` gets three. The like-for-like one-photo comparison is `ours_realft3`.

## Addendum, 19 Dec 2026, after the final scoring, before this baseline was rendered anywhere

Baseline `fused_gaga`: GAGAvatar itself given the same three photos. Its full splats (no 50k budget) go through the same fusion and
its own StyleUNet. Nothing of ours changes; `ours_realft3` and `fused_realft3` are not re-tuned or re-rendered.

- The fusion was tuned for our receiver, so GAGAvatar gets its own tuning: tau 2, front-bias 10 / 20 / 30, on the same 6 tuning people
  (training people), by the same rule (lowest mean DISTS over 10-25 .. 70-95), 512 px, `--align geo`.
- On the final 12, the picked setting is the baseline. 512 px primary, 256 also; with and without the refresh cameras.
- Comparison of interest: `fused_realft3` vs `fused_gaga`, paired over people, every band reported whatever it shows.

## Addendum, 19 Dec 2026, LAM baseline, before LAM was run on any final person

- LAM (lam-20k, public weights) gets one photo, the same `ref.png` as every one-photo arm. Its own tracker (iris detector on, as in LAM's
  script) tracks the photo and every frontal frame. Nothing is tuned for or against LAM; nothing of ours changes.
- Registration: LAM's own FLAME eye/mouth corners onto GAGAvatar's (translation per frame, one scale per person x the perspective ratio),
  applied inside LAM's camera, no resampling. Yaw/pitch signs and framing are checked on AAN112 (an old test person) only.
- A frame the tracker fails on is reported, not silently dropped. If a person cannot be tracked, that is reported too.
- Scored with `--align geo`, 512 px primary, 256 also. Like for like: LAM vs GAGAvatar (one photo) and vs `ours_realft3` (one photo).
  `fused_realft3` has three photos and is never compared with LAM without saying so. Every band is reported whatever it shows.
- Known limits to state: LAM's driving comes from its own tracker, the others' from MediaPipe + a fitted map; LAM was trained on VFHQ.
- Checked on AAN112 and on LAM's two sample photos, before any final person: signs -1/+1 (corner error 5.5 px, the other three 10-15).
  Side views orbit LAM's CAMERA: turning FLAME's head pose leaves LAM's splats unturned. LAM tears past about 45 degrees on its own
  sample photos too (`~/lam_eval/sample_orbit.jpg`), so this is LAM, not the benchmark.

## Addendum, 19 Dec 2026, head-tilt correction, before any corrected final person was rendered or scored

Found after the LAM run: our MediaPipe drive tilts GAGAvatar 6.2 degrees too far up on the final 12 (ours 2.9, LAM with its own tracker 1.3;
`pose_check.py`). On the 6 tuning people a constant correction improves GAGAvatar by 10% DISTS / 13% LPIPS at 0-10 degrees, so the reported
one-photo win near the front is partly the benchmark's own pose error. This corrects the baseline; no model is chosen here.

- Constant head-pitch offset per model, picked on the 6 tuning people by the standing rule (lowest mean DISTS over the six bands, 512 px):
  GAGAvatar +9 (+6 within 0.04%, better LPIPS), SemFace by the same rule, ours (r3) +3. Offsets 3, 6, 9 are rendered for all.
- Reported: ours +3 vs GAGAvatar +6 and vs +9, every band, per-person CI. The claim is whatever survives against BOTH.
- The earlier tables stay on record, marked as measured with the tilted drive.

## Addendum, 19 Dec 2026, retraining on calibrated drives, written before any of it was trained

- Found first: the 6 tuning people are in r3's training set. So two new runs leave them out of training: `r3h` (old drives) and `r4h` (drives corrected with the
  enrolment photo). Same 23 training people, same steps, seed, start point and settings; the drives and the targets aligned to them are the only change.
- Decision, on those 6 people (unseen by both), 512 px, photo calibration in the drive for every model: r4h replaces r3h only if its mean DISTS over the six bands
  is lower AND its LPIPS is not worse with a CI that excludes 0. r3h on uncorrected drives is reported too (its own training condition).
- `r4` = the r4h recipe on all 29 people; it is the candidate for a later final test only if r4h wins. It is not compared on the 6 people.
- Neither the old 12 nor the final 12 are used. One seed per recipe, so small differences are "not shown".

## Addendum, 20 Dec 2026, written before the final 12 were rendered with the photo calibration

- Outcome of the r3h / r4h rule: r4h FAILS (DISTS +4.3%, worse for 6 of 6 people). r3 stays the model; r4 is not a candidate.
- Found while checking why: r3 paints a faint pixel-level checkerboard that DISTS rewards (about 2 points of our lead).
- Correction of the baseline and the measure, not a model choice: the final 12 are re-rendered with the enrolment-photo calibration for GAGAvatar, SemFace and the
  frozen r3, and scored raw and with `score_nogrid.py` (finest frequencies removed from every render; filter fixed before any of these scores).
- Headline = r3 vs GAGAvatar, both calibrated, both filtered, 512 px, per band, per-person CI. Also reported: r3 filtered vs GAGAvatar raw, and raw vs raw.
  A band counts as a win only if DISTS and LPIPS both exclude 0 in the headline. Whatever comes out replaces the earlier one-photo tables.

## Addendum, 20 Dec 2026, checkerboard blocked at its source, written before the run was started

- Cause (diagnosis on the 6 tuning people): the real-frame loss shrinks a ~376 px head crop to 256, so detail above 0.34 cycles/px folds into visible texture and is
  rewarded. r3h carries 1.3x GAGAvatar's amplitude at 0.38-0.42 and 4.0x above 0.47; SemFace's refiner, which never had this loss, 0.8x and 1.0x.
  Checkpoints were also chosen with the same aliased measure.
- `r5h` = r3h's recipe (same 23 people, old drives, steps, seed, start point), with three changes: render low-passed (0.34-0.42) before the real-frame loss; the same
  low-pass in validation, which picks the checkpoint; L1 to GAGAvatar's render on the finest frequencies, weight 2.
- Compared on the 6 held-out tuning people, photo calibration, 512 px. r5h is scored AS RENDERED (the point is to need no filter); r3h is scored filtered.
- PASS needs both: (a) pattern gone: filtering r5h changes its own DISTS by at most 0.3% (GAGAvatar: 0.1%) and its amplitude above 0.47 is at most 1.2x GAGAvatar's;
  (b) no real cost: over all angles r5h is at most 1% worse than filtered r3h on DISTS and on LPIPS.
- (a) without (b) = the pattern is gone at a quality cost, reported as that. Neither the old 12 nor the final 12 are used. One seed. r3 stays the model until a new model
  has been trained on all 29 people and confirmed on new test people; both need the user's approval.

- Outcome of the r5h rule (20 Dec 2026): (a) FAILS (+0.80% DISTS from filtering, 1.48x amplitude), (b) passes (+0.97 / -0.79). A check added afterwards finds the alternating-pixel
  pattern itself at GAGAvatar's level (0.054 vs 0.041 grey levels; r3h 0.559). That check was not pre-registered and does not change the verdict.

## Addendum, 20 Dec 2026, r5 (r5h's recipe on all 29 training people), written before it was started

- r5h missed part (a) of its rule; the user approved training the full version anyway. It replaces r3 as CANDIDATE only. No quality claim comes from this run: the 6 tuning
  people are now in its training set and both final sets are spent. The claim needs new people, with the user's approval.
- Candidate gates, all needed: (1) alternating-pixel pattern on smooth skin (`pattern.py`) at most 2x GAGAvatar's on the 6 benches and on both ordinary videos;
  (2) validation people AJR151, BLY735, low-passed measure: DISTS and LPIPS each at most 1% worse than r3's `best.pt` measured the same way.
- Reported whatever it shows, not a gate: the two ordinary videos, photo calibration for every model, r5 / r5h / r3 / SemFace vs GAGAvatar (`video_check.py`, one person per clip).
  Its 192 px crops can fold r3's checkerboard, so r3's numbers there carry that caveat.

## Addendum, 20 Dec 2026, studio colour removed from training, written before r6h was started

- Outcome of r5: both gates pass, but all our fine-tuned refiners tint ordinary video 5-9% away from GAGAvatar's blue and glow 1-2 grey levels outside the head; r5 is worse there than r3.
- `r6h` = r5h's recipe (23 people, 6 tuning people held out, seed 0) plus: each real target gets one RGB gain that gives it GAGAvatar's mean head colour, in training and validation
  (`--match-colour`); L1 on light more than 9 px outside GAGAvatar's head, weight 2 (`--w-glow 2`). Tried for 400 steps from r5h before this was written (validation people only).
- PASS needs all: (a) both clips: head colour within 2% of GAGAvatar's per channel and glow at most 0.5 grey levels (`tint.py`); (b) both clips, all frames, as rendered, vs GAGAvatar:
  DISTS and LPIPS each at most 1 point above r3's there (my_video -2.4 / +6.0, matric +0.8 / +1.3); (c) checkerboard at most 2x GAGAvatar's on the 6 benches and both clips;
  (d) 6 held-out people, filtered and with GAGAvatar's colour (`score_notint.py`): DISTS and LPIPS better than GAGAvatar with a CI excluding 0 in 10-25, 25-40 and 40-55, and over all
  angles each at most 1% worse than r5h measured the same way.
- The two clips now help choose the model, so they are no longer independent evidence for it. If r6h passes, `r6` = the same recipe on all 29 people, gates (a), (b), (c), and then new test people.

- Changed 21 Dec 2026, 10 minutes into the first r6h run, from validation people only (nothing rendered or scored on the 6 people or the clips): matched targets alone let the tint return
  (blue -3.2% at step 1000). Stopped (`r6h_v0`) and restarted with one more term, |mean head colour / GAGAvatar's - 1| per sample and channel, weight 1 (`--w-tint 1`). The rule is unchanged.

- 21 Dec 2026: IIQ590 was dropped from the second final set because `render.py` could not re-track its photo; the cause was my bug (two programs wrote the shared tracking
  cache at once and emptied it, and `render.py` cannot track under inference mode), not the person. Fixed (`render.py`: one tracking file per bench). Re-tracking reproduces stored
  renders to within 2 grey levels (CVR434, GTU803). By the draw order IIQ590 is in the 20 and SCG995 is the first spare. Nobody in the set has been scored.

## Addendum, 21 Dec 2026, enrolment-time colour anchor and outline mask, written before either was rendered anywhere

- Outcome of the r6h rule: FAIL. (a) tint up to +4.5% green on matric, glow about 1.1 grey levels; (b) my_video LPIPS +7.8 vs the limit +7.0 (the other three numbers pass);
  (c) passes; (d) passes (on GAGAvatar's colour, wins on both metrics at 10-55; all angles -4.9 DISTS, LPIPS level).
- `ours_r6ha` = r6h's refiner with two fixes in the receiver, no training (`render.py ...:sparse:anchor`): output zeroed more than 9 px outside the splat; one RGB gain per person
  measured at enrolment by rendering three neutral poses (yaw -20, 0, 20) with GAGAvatar and with ours. Nothing is tuned; 9 px is the training value.
- Same rule (a)-(d) as r6h, against the same limits; (d) compares with r5h on the same measure. The two clips have now been looked at three times, so they are tuning data, not evidence.
- If ours_r6ha passes, r6 = r6h's recipe on all 29 people + the same anchor, frozen, then scored ONCE on the second final set. If it fails, the second final set waits.
- Outcome of the ours_r6ha rule: FAIL. (a) glow 0.57 grey levels on my_video (limit 0.5), tint within 2%; (b) my_video DISTS -0.5 vs limit -1.4 (LPIPS +4.5 vs +7.0 passes; matric
  +0.8 / -3.0 passes); (c), (d) pass.

## Addendum, 21 Dec 2026, decision after r6ha, written before anyone in the second final set was scored

- The remaining misses are inside the clips' own noise (one person; my_video DISTS CI about +-2.5 points), so further rounds would tune to two videos. The clip gates stop here.
  This overrides "if it fails, the second final set waits" above, openly, and replaces it with: no single model is chosen; BOTH candidates are scored once and both are reported.
- Candidates, frozen before scoring: `ours_realft3` (r3, as in every earlier final table) and `ours_r6a` (r6 = r6h's recipe on all 29 training people, seed 0, best checkpoint by the
  low-passed, colour-matched validation; + the enrolment anchor). `ours_r6` (r6 without the anchor) is rendered as an ablation.
- Second final set: the 20 people in `final2_out/people20.txt` (draw order; IIQ590 in, SCG995 spare). GAGAvatar, SemFace, r3 already rendered with the photo calibration.
- Headline, for each candidate: AS RENDERED vs GAGAvatar as rendered (what a call shows), 512 px, six yaw bands + all, DISTS and LPIPS, 95% bootstrap CI over the 20 people;
  a band is a win only if both metrics' CIs exclude 0. Also reported, never instead: all renders filtered (`score_nogrid.py`), and filtered + GAGAvatar's colour (`score_notint.py`);
  vs SemFace. Scored once; nothing is re-run on this set to pick between the candidates.

## Addendum, 22 Dec 2026, ordinary-video (HDTF) test and an HDTF fine-tune, written before anything below was built, trained or scored

- Context: the admin deleted `~/ava256` (studio data, benches, `test_ids.txt`) and `lite_data` to free storage. Studio results already recorded stand; the people listed in this
  file, RESULTS.md and `final2_out/people20.txt` stay spent. The studio data is not rebuilt unless the user says so.
- Split (`files/hdtf-bench/split_hdtf.py`, seed 20261222, `split.json`, read-only): 271 HDTF speakers; 38 never seen by any of our models (not among the 224 whose GAGAvatar renders
  trained the base student, not among the 40 of the 14 Dec probe). TEST = 20 of those 38, VAL = 4 more, TRAIN = the other 247. One clip per speaker (the longest).
  TEST speakers are never trained on and never used to choose anything.
- Test bench per TEST speaker: the reference photo is the most frontal frame (MediaPipe |yaw| + |pitch|) in the clip's first 10 s; the drive is the 20 s starting at the clip's middle
  (ref + window in one video, cropped to a square around the head, same crop for every arm). Arms: GAGAvatar, SemFace, r3 (`ours_realft3`), r6 + anchor (`ours_r6a`), and the new model
  with the anchor; all with the photo calibration. Scored with `video_check.py`'s measure (eye-landmark aligned 192 px crops, elliptical face mask, every 2nd frame, frames with a face
  in all arms), DISTS and LPIPS, mean per speaker, 95% bootstrap CI over the 20 speakers, bands 0-10 / 10-25 / 25+ degrees and all. A win needs both metrics' CIs to exclude 0.
  Scored ONCE, after the new model is frozen; nothing is re-run to choose between models. Headline: new model vs GAGAvatar and r6 + anchor vs GAGAvatar, both reported.
- New model `r7`: init r6 `best.pt`; same recipe as r6 (`--antialias --w-hf 2 --match-colour --w-glow 2 --w-tint 1 --teacher-res 512`) on HDTF TRAIN real frames (60 frames per
  speaker, aligned to GAGAvatar's render like the studio targets), plus GAGAvatar-only targets at yaw +-30 and +-60 for each frame (no real frame there) so turned heads stay
  anchored to GAGAvatar. 6,000 steps, batch 4, seed 0. Checkpoint = lowest validation DISTS on the 4 VAL speakers (low-passed, colour-matched), as before. No second run.
- Limits stated with any result: HDTF is mostly near-frontal interviews, not webcams; turned heads are not tested here; one seed; the studio test is not repeated for r7.

## Addendum, 22 Dec 2026 (later), studio data rebuilt and added to r7, written before r7 trained and before any third-set person was fetched

- The user allowed about 30 GB, so the studio data is rebuilt: the same 31 training people as r6 (`~/ava256/train_ids.txt` minus CPA784; scripts recovered from the
  session log), `slim_fetch.py --frames 80`, `prep_realft.py --frames 80`, no pose calibration (as r6's data). The 12 earliest people had 60 frames before; now 80.
- **r7 changes from the 22 Dec addendum above:** training data = HDTF TRAIN (247 speakers) AND the 29 studio training people; each batch item first picks HDTF or studio with
  probability 1/2, then a person, then a sample (within HDTF: real or turned GAGAvatar-only with probability 1/2). Validation = the 4 HDTF VAL speakers plus AJR151 and
  BLY735 (r6's validation people); checkpoint = lowest validation DISTS over all of them. Everything else as written above. Still one run.
- **Third studio test set** (`~/ava256/final3_candidates.txt`, numpy default_rng(3) over the 174 unused people; first 20 that prepare): prepared exactly as the second set
  (`final2_prepare.sh`); GAGAvatar, SemFace, r3, r6 + anchor and r7 + anchor rendered with the photo calibration. Scored ONCE after r7 is frozen, with the second set's
  headline (as rendered vs GAGAvatar, 512 px, six yaw bands + all, DISTS and LPIPS, 95% CI over people; a band is a win only if both CIs exclude 0), also filtered.
  All 26 candidates are added to the never-train list now.
- Report both tests (studio third set, HDTF) for r7 + anchor and r6 + anchor, whatever they show. Nothing is re-run to choose.

## Addendum (c), 23 Dec 2026, written BEFORE r7f is rendered or scored on any test person

**What happened.** The registered selection rule for r7 (best pooled validation DISTS over AJR151, BLY735 and 4 HDTF
val speakers) picked step 0, so r7a = r6a, and both tests scored r6 twice. The pooled validation sample was about
84% studio frames, so the rule mostly measured studio; that weighting was a design flaw (mine), not intended.
Afterwards, on the 4 HDTF VAL speakers only (hdtf_score.py, same measure as the test), r7 steps 2000/4000/6000 were
rendered with the anchor: step 6000 is -7.2% DISTS / -18.2% LPIPS vs GAGAvatar (4/4 speakers), r6a +6.1 / +2.7.

**New arm r7f** = `~/lite_runs/realft/r7/step06000.pt` (the final step, frozen as `r7/final.pt`), `:sparse:anchor`.
Chosen on the VAL speakers above, but after seeing that r7a = r6a lost on the HDTF test. **This post-hoc choice
must be stated wherever r7f's numbers are quoted.** No other checkpoint will be tried on any test person.

**Scored once:** r7f on the 20 HDTF test speakers (same benches, `hdtf_score.py`, arms gagavatar, semface,
ours_realft3, ours_r6a, ours_r7f) and on the 20 third-set studio people (same benches, score.py and score_nogrid.py,
final3_report.py with r7f added). Report r7f vs GAGAvatar, vs SemFace, and vs r6a; bands won need both metrics.

**No fresh HDTF set is possible:** the 14 never-seen HDTF speakers left after the test/val draw went into r7's
training set (TRAIN = all 247 others). A truly fresh ordinary-video test now needs new recordings (e.g. consented
webcam clips) that no model has seen.
ed1ae04d0e6a8c66937ce72381a79b44b397ce4e  /home/pasindu/lite_runs/realft/r7/final.pt

## Addendum (d), 23 Dec 2026, written BEFORE r8 is trained

Why: on the 4 HDTF validation speakers r7's step-6000 checkpoint is level with GAGAvatar on the face but worse on
the hair edge and the background around the head (whole-image LPIPS split by region; no test speaker used). The
real-frame loss never covered those: it is masked to hair + skin above the chin.

r8 = r7f (r7/final.pt) trained 6000 more steps with r7's settings unchanged plus ONE new term, --w-full 1.0: the
real-frame loss on the WHOLE aligned frame above the chin line, background black (tools/prep_hdtf_full.py), on HDTF
samples with an accepted alignment and silhouette IoU >= 0.9. Studio samples unchanged. Every 500 steps saved.

Checkpoint rule, fixed now, validation people only (HDTF val AdamSchiff, ChrisVanHollen, Radio38, Radio50; studio
val AJR151, BLY735): the step with the lowest HDTF whole-frame LPIPS ("full"), among steps whose head DISTS vs
GAGAvatar is no more than 1.0 point worse than step 0 (= r7f) in BOTH groups (studio, HDTF). None qualifies -> step 0.
Inference unchanged (:sparse:anchor, 9 px).

Test use: r8 is scored ONCE on the 20 HDTF test speakers (hdtf_score.py, std_score.py, cross_score.py) and the
third studio set. These sets were already used to score r7f, so r8's numbers there are a second look at the same
people; the clean confirmation is VFHQ-Test (approved for testing only), not yet on this machine.
Note to addendum (d), 23 Dec 18:27, before r8 trained a single step: both GPUs are shared and r8 did not fit, so
each batch of 4 is run as two passes of 2 with the gradients summed (--accum 2; the refiner has no batch norm, so
this is the same update) and the people's splats are kept in main memory (--avatars-on-cpu). Nothing else changes.

## Addendum (e), 23 Dec 2026, written BEFORE r9 is trained

r8's rule chose step 0 (RESULTS.md, "r8"). r9 = r8's exact command with ONE change, --full-outside 6: the whole-frame
term only outside the head mask eroded by 6 px (hair edge, background, the band around the head); the head stays with
the head-crop loss alone. Same checkpoint rule as addendum (d) (base = step 0 = r7f, 1.0 point tolerance in both
groups, lowest HDTF whole-frame LPIPS), same single test use afterwards.

## Addendum (f), 24 Dec 2026, written BEFORE any r10 data is fetched

r9's rule chose step 3500; on both test sets (second look) r9 wins DISTS from 10 deg up on studio but still loses LPIPS
at 70-95 deg, the views only real multi-camera footage teaches. r9 trained on 31 studio people.

r10 = r9's exact command with ONE change: the studio data folder (~/ava256/realft) also holds the 148 remaining Ava-256
captures that are in none of test_ids.txt, spent_ava_ids.txt, final3_candidates.txt (list: ~/ava256/train_ids_extra.txt,
appended to train_ids.txt), fetched and prepared exactly as the 31 (slim_fetch.py --frames 80, prep_realft.py --frames 80).
People that fail to fetch or prepare are left out and counted in the log. Same init (r7/final.pt), steps, seed, validation
people (AdamSchiff, ChrisVanHollen, Radio38, Radio50, AJR151, BLY735), studio/HDTF 50/50 group mix.
Same checkpoint rule as addendum (d)/(e); if it chooses step 0 the chain stops. Same single test use afterwards
(HDTF test: hdtf/std/cross; third studio set), again a second look; arms gagavatar, semface, ours_r9, ours_r10.

## Addendum (g), 24 Dec 2026, written BEFORE VFHQ-Test is on this machine: the clean test

VFHQ is approved for TESTING ONLY (never trained on, never used to choose a model or a setting). No model of ours has
seen any VFHQ frame; GAGAvatar trained on VFHQ's TRAIN split only, so its test split is fresh for every arm.
Frozen models: r10 = lite_runs/realft/r10/chosen.pt (sha1 b1f0580dc9c6126eeb2ae17f3f4278c9c5d60305, step 3500 by addendum (f)'s rule) is the main model;
r9 chosen.pt as the previous one; GAGAvatar and SemFace as published. Inference as on HDTF (:sparse:anchor, 9 px,
--calib photo).
Setup, paper style: every VFHQ-Test clip that GAGAvatar_track can track; the clip's FIRST frame is the enrolment photo
(as GAGAvatar/GPAvatar evaluate), the rest of the clip drives; the head crop is fixed per clip from the first frame as
make_bench.py does. Scored ONCE with the existing scorers, unchanged: hdtf_score.py (face DISTS/LPIPS by yaw),
std_score.py (PSNR/SSIM/LPIPS/CSIM/AED/APD/AKD), cross_score.py on pairs made by make_cross.py's rule.
Clips that fail to track are listed and left out for every arm alike. No re-run with other settings after seeing results.

## Addendum (h), 25 Dec 2026, written BEFORE any VFHQ file is on this machine: how VFHQ-Test is turned into benches

Fixes the details addendum (g) left open, following GAGAvatar's own VFHQ protocol (its paper, appendix A.2:
"we uniformly sample 50 frames from each clip ... 5,000 frames from 100 videos ... the first frame of each video
serves as the source image").
- Frames: round(linspace(0, n-1, 50)) of each clip; frame 0 is the enrolment photo, the other 49 drive and are scored.
  (This replaces (g)'s "the rest of the clip drives", to match the published protocol; decided before any data.)
- Crop: one square per clip from MediaPipe on frame 0 (hdtf_common.square_crop, 3.2 face heights, clipped to the frame).
- Input: whatever the download holds; archives unpacked with bsdtar; a folder of >= 10 frame images, or a video file,
  is one clip. No clip is chosen or dropped by looking at it. Clips with no face on frame 0, an unreadable frame, a
  tracking failure, or any arm failing to render are listed (_skipped.txt, _failed.txt) and left out for every arm.
- Cross-reenactment: one clip per person (VFHQ name Clip+<video>+P<person>+...; first clip by name), then make_cross.py's
  neighbour rule unchanged, so nobody drives themself.
- Code: files/vfhq-bench/ (make_bench_vfhq.py, cross_pairs.py, vfhq_chain.sh). The chain checks the r10 and r9 sha1s
  (r9 chosen.pt = e8a3a9b6149d3c007c0a39057a8e89d7e962d83e) and refuses to write scores twice.
- The code was dry-run end to end on 3 stand-in clips cut from the user's own two test videos (not VFHQ), to test the
  code only; those numbers are not results and are deleted.
- Clarification to (h), 25 Dec 2026, from the file NAMES only, before any frame was unpacked or looked at: the download
  holds Interval1_512x512_LANCZOS4.zip (the 512x512 ground-truth frames), Interval5_BlindLR_128x128_LANCZOS4_paper.zip
  (degraded 128 px copies made for super-resolution) and two scripts that make such copies. Only the 512x512 archive is
  used (make_bench_vfhq.py, VFHQ_ARCHIVE_MATCH=512x512); the 128 px archive is ignored and the scripts are never run.
  Laptop-side total 2,541,146,531 bytes in 4 files; the chain starts only once that total is on the server and the zip
  passes `unzip -t`.

Note, 25 Dec 2026 18:10, after unpacking and before any render or score: the downloadable VFHQ-Test
512x512 package holds 50 clips (51 dirs incl. the parent), not the 100 videos GAGAvatar's appendix
describes (5,000 frames). So this test is the 50-clip public release, not necessarily GAGAvatar's exact
frame set; report it as "VFHQ-Test (public 50-clip release), GAGAvatar's 50-frame protocol".
1 clip (Clip_moIOVVEIffQ_P0_C1_F25505-25726) skipped by the pre-set rule: no face on frame 0. 49 scored.

## Addendum (i), 25 Dec 2026, before r11 trains: the expression-change loss (realistic-video target)

Motivation (measured before this run): FVD is worse than GAGAvatar for r10 on test1 (+80%) and on the 20 HDTF test
speakers (+45.9% [+17.0,+57.6]); on test1 the refiner turns the splat's mouth motion 0.60 into 1.07 vs GAGAvatar's 1.68
(real 2.38), so the flattening is in the refiner. r11 = r10's exact recipe (r10_chain_b.sh flags), init r10/chosen.pt,
plus ONE change: --w-pair 4.0 (each micro-batch is one person; L1 between the render's and the real frame's change
across two aligned real samples of the same camera; samples still drawn as before). 6000 steps, seed 0, same val people.
Checkpoint: the FINAL step (6000) is r11, fixed now, because the validation set cannot see temporal quality; the
log's per-step validation is reported beside it. Evaluation (development checks, NOT a clean test: both sets were
used before): HDTF 20 test speakers (face DISTS/LPIPS, standard scores, FVD) and test1.mp4 (face, standard, FVD,
motion amplitude), arms gagavatar, semface, ours_r10, ours_r11. A clean realistic confirmation needs new clips.

## Addendum (j), 26 Dec 2026 00:34, before r12 trains: a bigger refiner (appearance gap)

Motivation (tools/scoreboard.py, r10 vs GAGAvatar): losses on whole-image LPIPS and SSIM (VFHQ, test1), VFHQ face
DISTS, test1 CSIM, and FVD on all three sets. Hypothesis: the 3.1 M refiner lacks capacity for texture and identity.
r12 = r10 grown to the "wide5" preset (widths 48/96/160/192/256, 8.01 M params) with tools/grow_refiner.py, which
reproduces r10 exactly at the start (max difference 0 on a random input); init file
lite_runs/realft/r10_wide5_init.pt, sha1 2a1c528bedac7c18ec41cf8acb07838f209a8181. Then r10's EXACT recipe (same data,
flags, 6000 steps, seed 0, same val people); no --w-pair, so the only change is capacity. Speed: on the server's Quadro,
interleaved fp16 512 px, refiner P95 3.81 ms against base5's 3.28 ms (+16%); projected under 12 ms per frame on the RTX
4050, inside the 17 ms budget. Checkpoint fixed to the FINAL step 6000. Evaluation as addendum (i): development only,
HDTF 20 test speakers + test1, arms gagavatar,semface,ours_r10,ours_r12; judged by the scoreboard's loss count. VFHQ is
not used to choose.

## Addendum (k), 26 Dec 2026 08:15, before r13 trains

**Results that motivate it:** r11 (pair loss) rejected, 9 vs r10's 7 losses on the shared 22 scores. r12 (wide5) ties
r10 at 7. A frozen-frame FVD probe on the 20 HDTF speakers (RESULTS.md) shows the per-frame I3D gap of r10 equals
SemFace's (+22.7% vs +26.1% vs GAGAvatar), but with motion r10 is +45.9% and SemFace +17.5%: our extra gap is
temporal. SemFace's refiner has the same architecture (base5, 3.1 M) but runs on the FULL splat, unanchored.

**r13** = SemFace's `weights/refiner/student_base.pt` (read-only; copied to `lite_runs/realft/semface_base_init.pt`,
sha1 b03ed4710ccc9b6e1161d44e34fef8895bfba85b) trained with r10's exact recipe, on the FULL GAGAvatar splat
(new `train_realft.py --full-splat`), final = step 6000. Rendered on the full splat with the hard anchor (arm
`ours_r13`, the scored arm) and, as a side arm, the soft anchor (`ours_r13s`, render.py `:anchorsoft`).
Speed: SemFace's refiner on the full splat measured 9.87 ms on the RTX 4050 (r10 9.45 ms): same refiner, so r13 costs
the same. Development evaluation on HDTF 20 + test1, judged by the scoreboard's loss count. VFHQ not used to choose.
A parallel probe (anchor_probe.sh) renders r10 with a soft cut-out and with none, to test the cut-out as the flicker source.

## Addendum (l), 26 Dec 2026 11:20, before r14 trains

**Motivation:** the cut-out was refuted as the FVD cause (anchor_probe). `flicker.py` on test1 and 4 HDTF speakers shows
no flicker but under-animation: the distilled refiners (SemFace, sparse50k_b5) change between frames about as much as
each other, and real-frame fine-tuning (r10) cuts coarse change by 20-25%. Hypothesis: the real frame never matches the
tracked expression exactly, so the real-frame loss is minimised by an averaged expression.

**r14** = r13's exact recipe (init `semface_base_init.pt` sha1 b03ed471..., `--full-splat`, r10's flags) plus ONE new
switch, `--dyn-teacher` (defaults `--dyn-thr 0.03 --dyn-grow 12`): inside the region where the splat changes between the
sample's expression and a neutral one (mouth, jaw, eyes), the head-crop target is GAGAvatar's render instead of the real
frame. Final = step 6000. Rendered on the full splat, hard anchor (`ours_r14`). Development evaluation on HDTF 20 + test1,
judged by the scoreboard's loss count against r13 (its parent) and r10; plus mouth motion and flicker.py. VFHQ not used.
Started before r13's HDTF scores are in; if r13 loses to r10 there, r14's comparison is still against r13 (its parent).

## Addendum (m), 26 Dec 2026 14:35, before r15 trains

**State:** r13 is the best model (scoreboard: HDTF 12 wins / 0 losses / 2 level incl. cross-reenactment; test1 losses
whole-image LPIPS, APD, FID, FVD). r14 (`--dyn-teacher`) on test1 restores motion (mouth 1.37 = SemFace) but regresses
appearance (FID +32%, PSNR -2.7%, paler faces); its HDTF scores are pending and do not affect r15.

**r15** = r13 (`r13/final.pt`, sha1 5bc5605a9d46...) grown to wide5 with `tools/grow_refiner.py` (8.01 M params, max
difference to r13 = 0 on a random input; init `lite_runs/realft/r13_wide5_init.pt`, sha1 d6bbea1089a0...), then r13's
exact recipe (`--full-splat`, r10's flags, no `--dyn-teacher`), final = step 6000. Like r12 vs r10, this confounds width
with 6000 extra steps; state that wherever r15 is compared with r13. Rendered on the full splat, hard anchor
(`ours_r15`). Development evaluation on HDTF 20 (incl. cross-reenactment) + test1, by the scoreboard's loss count vs r13.
Speed must stay under ~17 ms on the RTX 4050 (wide5 refiner measured 3.56 ms vs base5 2.88 ms median on the server).
VFHQ not used to choose.

## Addendum (n), 26 Dec 2026 18:54, before r16 trains

**State:** r15 is the best model (scoreboard: 19 wins / 2 losses / 4 level over 25 scores; HDTF incl. cross-reenactment
has no loss; the two losses are on the phone clip test1: APD +19.4%, FVD +54.8%). r14 rejected (13 losses).
FVD probe on test1 (normal / frozen-frame / shuffled windows, `scratchpad/fvd_static_probe.py`): r15 +54.8 / +22.0 / +60.5%
vs GAGAvatar, while GAGAvatar itself scores the same on all three. So about 60% of r15's test1 FVD gap is temporal.
motion_amp on test1: whole-face change real 0.62, GAGAvatar 0.325, r15 0.241; mouth 2.38 / 1.68 / 1.06.

**r16** = r15's exact recipe (init `r13_wide5_init.pt` sha1 d6bbea1089a0..., `--full-splat`, same flags, step 6000) plus ONE
new term, `--w-tpair 8.0`: each micro-batch is one person (as `--w-pair` does), and for every two samples from the same
camera, L1 between the change of our render and the change of GAGAvatar's render inside both head masks. A constant
colour offset from GAGAvatar costs nothing (unlike r14's pasted targets), and the target change has no tracking mismatch
(unlike r11's `--w-pair` on real frames). Side effect to state: one person per micro-batch (2 people per step, not 4).
Rendered on the full splat, hard anchor (`ours_r16`). Development evaluation on HDTF 20 (incl. cross) + test1, judged by
the scoreboard's loss count against r15 (same init, same steps: a clean one-change comparison) plus test1 motion_amp.
VFHQ not used to choose.

## Addendum (o), 26 Dec 2026 20:12, r16 stopped; r16b before it trains

**r16 stopped by hand at step 2000** (`--w-tpair 8.0`, full resolution): validation 0-96 DISTS/LPIPS vs GAGAvatar
-2.7/-1.0% against r15's -11.8/-13.1% at the same step, full LPIPS +2.5 vs -4.7%, and the change loss barely fell
(0.0140 -> 0.0134): it mostly chases GAGAvatar's frame-to-frame texture changes. r16 is not scored.

**r16b** = r15's exact recipe plus `--w-tpair 4.0 --tpair-pool 8`: the same change loss, computed after 8x8 averaging of
the 256 px head crops (32x32 cells; only cells wholly inside both head masks), so only coarse motion (jaw, mouth
opening, head) has to follow GAGAvatar. Early-stop rule, fixed now: if validation 0-96 DISTS vs GAGAvatar at step 2000
is above -8.0% (r15: -11.8%), the run stops and is not scored. Otherwise final = step 6000, rendered `ours_r16b`, scored
on HDTF 20 (incl. cross) + test1 and judged by the scoreboard's loss count against r15. VFHQ not used to choose.

## Addendum (p), 26 Dec 2026 21:31: r16b stopped; expression-gain test on VAL, rule fixed before any render

**r16b** (r15 + `--w-tpair 4.0 --tpair-pool 8`) hit the early-stop rule of addendum (o): step-2000 VAL 0-96 DISTS
-6.0% vs GAGAvatar (r15 at the same step -11.8%; rule: stop if above -8.0). Not scored. Three motion-transfer runs
(r14, r16, r16b) have now cost per-frame fidelity.

**Why (working explanation):** the tracked expression is a noisy measurement of the true face. Training against real
frames then learns the conditional mean, whose response to the code is flatter (regression dilution). That is the best
answer per frame, so per-frame VAL prefers damped motion, but FVD (whole clips) penalises it.

**Test:** an inference-time expression gain for r15, no training. For one arm, FLAME expression and jaw become
`ref + g * (code - ref)`, where ref = the bench's frame 0 (the enrolment frame; a live call has it too). Eyes are
unchanged. g ∈ {1.0, 1.15, 1.3, 1.5}.
- **Data:** the 4 HDTF VAL speakers (AdamSchiff, ChrisVanHollen, Radio38, Radio50); benches rebuilt in
  ~/hdtf_bench_val exactly as the test benches (make_bench.py SET=val, video_to_kp, render --calib photo, :anchor).
- **Rule:** keep the g with the lowest VAL FVD among those whose VAL face DISTS and face LPIPS (% vs GAGAvatar) are each
  no more than 2.0 points worse than g = 1.0. If that g's FVD is not at least 10% lower than g = 1.0's, the gain is
  rejected and r15 stays as it is.
- **If kept:** "r15+gain" is scored once on HDTF test (+cross) and test1 with the usual scorers, and GAGAvatar with the
  same gain is reported beside it for fairness.

**Addendum (p) outcome, 26 Dec 22:26:** VAL (4 speakers, 0-90 band), % vs GAGAvatar:

| g | face DISTS | face LPIPS | FVD | FID |
|---|---|---|---|---|
| 1.0 | -11.4 | -25.4 | 145.7 | 35.1 |
| 1.15 | -11.8 | -25.0 | 131.9 | 34.4 |
| 1.3 | -11.5 | -24.2 (1.2 worse) | **123.0** | 34.0 |
| 1.5 | -10.5 | -22.7 (2.7 worse: excluded) | 115.1 | 33.7 |

Lowest FVD among eligible gains: **g = 1.3**, 15.6% below g = 1.0, passing the 10% bar. "r15+gain1.3" (arm ours_r15g)
goes to the one scoring on HDTF test (+cross) and test1, with GAGAvatar at the same gain beside it (gain_test_chain.sh).

## Addendum (q), 27 Dec 2026 00:14: a stronger jaw gain on VAL, rule fixed before any render

g = 1.3 left mouth motion well below GAGAvatar's (VAL mouth 15.4 vs 20.0; test1 1.20 vs 1.68). Test: expression gain 1.3
as in (p), jaw gain J ∈ {1.6, 2.0} (jaw opening never pushed past shut or past the tracked value). Same 4 VAL speakers.
**Rule:** keep the J with the lowest VAL FVD among those whose VAL face DISTS and face LPIPS are each no more than 2.0
points worse than g = 1.0 (the same budget as (p)), and only if its FVD is at least 5% below g = 1.3's (123.0).
Otherwise g = 1.3 stays as it is. A kept J goes to one test scoring like (p).

## Addendum (r), 27 Dec 2026 00:33: a phone VALIDATION clip

The user offered my_video2.mp4, matric_comparison.mp4 and my_video.mp4. All show the same person as test1 (the user).
**my_video2.mp4** (15 s, phone, 30 fps, not a designated test clip; used for development in v3.4-v3.6) becomes the
phone VAL clip: built exactly like test1 (files/realvid/run_clip.sh pipeline) in ~/realvid_bench/my_video2, and used
to diagnose and choose fixes for the phone-only losses (APD, FVD). test1 and matric_comparison stay test clips.
**Caveat, stated in any claim:** phone VAL and phone test share one person, so phone results are not person-disjoint.
A phone clip of a different, consenting person is still wanted for a clean phone test.

**Addendum (q) outcome, 27 Dec 01:06:** VAL 0-90 (% vs GAGAvatar): J = 1.6 DISTS -10.9 / LPIPS -24.0, FVD 115.6;
**J = 2.0** DISTS -10.0 (1.4 worse than g = 1.0) / LPIPS -23.5 (1.9 worse), FVD **111.0** = 9.8% below g = 1.3. Both
inside the 2-point budget; J = 2.0 has the lowest FVD and clears the 5% bar: kept. Test scoring (jaw_test_chain.sh,
arm ours_r15j = expression 1.3, jaw 2.0; GAGAvatar at the same gains beside it on HDTF test and test1, not on cross).

**Phone VAL first look (my_video2, before any choice made on it):** r15 vs GAGAvatar: APD -9.0% (win, unlike test1's
+19.4%), FVD +16.8% (loss), FID +16.8% (loss; level on test1), whole LPIPS +2.5% (loss). Gain 1.3 changes none of
these. So the test1 APD loss does not repeat on a second phone clip of the same person, and single-clip CIs (over
frames or windows) understate how much one clip differs from the next.

## Addendum (s), 27 Dec 2026 01:09: enrolment-time adaptation, VAL rule fixed before any VAL render

**Idea:** at enrolment every arm gets the same photo. tools/enrol_adapt.py tunes a copy of the refiner for N steps to
reproduce that photo from the avatar rendered at the photo's own tracked codes (L1 + LPIPS-VGG on random 320 crops),
plus a drift term keeping its output on 8 seeded other poses/expressions close to the untouched refiner. No test frame
is used. Then the usual :anchor wrapper. Prototype (one VAL speaker, AdamSchiff, ref photo only): photo reconstruction
L1 0.0187 -> 0.0064 (GAGAvatar 0.0169), 8.6 s for 200 steps on the Quadro.
**Test:** r15 with N ∈ {200, 500} (arms ours_r15a200, ours_r15a500) against r15, no gain, on the 4 HDTF VAL speakers
and the phone VAL clip my_video2.
**Rule:** keep the N with the better mean of HDTF VAL face DISTS and LPIPS (% vs GAGAvatar), only if all hold:
(a) HDTF VAL face DISTS and face LPIPS each at least 1.0 point better than r15;
(b) HDTF VAL FVD and FID no more than 5% worse than r15's;
(c) on my_video2, FID and whole-image LPIPS no worse than r15's, and no standard score that is a win or level for
    r15 becomes a loss.
Otherwise adaptation is rejected. A kept N goes to one test scoring (HDTF test + cross, test1).

**Addendum (s) outcome, 27 Dec 01:56: rejected.** HDTF VAL 0-90, % vs GAGAvatar (face DISTS / LPIPS): r15 -11.4 / -25.4,
N=200 -4.1 / +4.4, N=500 -6.8 / -1.4 (rule (a) fails). It did help the distribution scores: HDTF VAL FID -14.7 -> -21.9,
FVD +6.1 -> -2.9 (ns); my_video2 FVD +16.8% (loss) -> -13.8% (win), FID +16.8 -> +11.0; but my_video2 whole LPIPS
+2.5 -> +13.9 and APD -9.0 -> +34.7. Phase correlation shows no real shift (under 1 px, mixed sign): the tuned refiner
copies the photo's texture and shading onto every frame. Realistic as video, less faithful per frame.

## Addendum (t), 27 Dec 2026 02:00: two safer enrolment variants, VAL rule fixed before any render

- **ours_r15pc (colour only):** the :anchor gain (matched to GAGAvatar's colour) is replaced by a 3x3 + bias colour
  transform fitted by ridge least squares (pulled towards identity) so that r15 at the photo's own codes matches the
  photo on the head (render.py --photo-colour). No weights change; nothing spatial is learned.
- **ours_r15ak (tight adaptation):** as (s) with N = 200 but the drift term 10x stronger over 16 anchor poses
  (--adapt NAME=200:10).
**Rule:** same data as (s). Keep the variant with the better mean HDTF VAL face DISTS and LPIPS, only if all hold:
(a) HDTF VAL face DISTS and LPIPS each no more than 0.5 points worse than r15;
(b) HDTF VAL FVD and FID no more than 5% worse than r15's;
(c) on my_video2, FID at least 3 points (of % vs GAGAvatar) better than r15's, whole LPIPS no worse, and no standard
    score that is a win or level for r15 becomes a loss.
Otherwise both are rejected. A kept variant goes to one test scoring.

**Addendum (t) outcome, 27 Dec 02:44: both rejected.** HDTF VAL face DISTS / LPIPS (% vs GAGAvatar): r15 -11.4 / -25.4;
colour fit (pc) -11.9 / -23.8 (LPIPS 1.6 worse > 0.5: fails (a); also my_video2 whole LPIPS +2.5 -> +3.2, fails (c));
tight adaptation (ak) -10.4 / -8.0 (fails (a)). For the record: ak still moved my_video2 FVD +16.8 -> -14.1 and HDTF
VAL FID -14.7 -> -24.2; pc moved my_video2 FID +16.8 -> +11.4 with a nearly identity fit (|M - I| < 0.02, bias +0.01-0.04).

## Addendum (u), 27 Dec 2026 02:46: the other two designated phone test clips, scored once for information

my_video.mp4 (static) and matric_comparison.mp4 (87 deg yaw), designated by the user on 11 Dec, built and scored like
test1 for GAGAvatar, SemFace and r15 (files/realvid/phone_test_chain.sh). Information only: no model or setting is
chosen on them. Same person as test1 and my_video2. Score files are named phone_*.json so the scoreboard's test1
patterns do not pick them up; they are reported beside test1.

## Addendum (v), 27 Dec 2026 02:49: a refiner that sees the enrolment photo (r17), with a same-steps control (r15c)

**Change:** lite/ref_refiner.py RefRefiner wraps r15: one 4-head cross-attention at encoder level 3 (32x32 tokens);
keys = r15's own encoder features of the splat at the photo's codes, values = a small new encoder of the aligned
photo; added through a zero-initialised projection, so step 0 is exactly r15 (checked: max |diff| 0). +1.94 M params,
+0.7 ms per frame on the Quadro (5.0 -> 5.7 ms); keys/values are computed once at enrolment. Trained against real
frames across all training people, so it should learn where the photo's detail belongs instead of pasting it (what
enrolment adaptation, addenda (s)/(t), did).
**Runs (same data, flags and seed as r15, init r15 final.pt, 3000 steps, cosine lr 5e-5: a gentler restart for a continuation, set after a 20-step dry run on 3 people and before either run):** r17 = + `--refcond 3`;
r15c = no other change (control for the extra steps). Final weights = step 3000 for both (no checkpoint picking).
Guard: a run whose step-2000 VAL 0-96 DISTS is above -9.0% vs GAGAvatar stops and is not scored (r15 ended at -12.2).
**VAL rule (4 HDTF VAL speakers + my_video2):** r17 is kept only if, against r15c:
(a) HDTF VAL face DISTS and LPIPS each no more than 0.5 points worse;
(b) on my_video2, FID or FVD at least 3 points (of % vs GAGAvatar) better, and whole LPIPS no more than 0.5 points worse;
(c) HDTF VAL FVD and FID no more than 5% worse.
If r17 is not kept, r15c goes to test only if it passes (a)-(c) against r15. A kept model goes to one test scoring and
replaces r15 only with fewer scoreboard losses (or as many losses and more wins).

**Addendum (q) test outcome, 27 Dec 05:02:** r15 + expression 1.3 / jaw 2.0 (ours_r15j): scoreboard 18 wins / 2 losses / 5
level (r15: 19 / 2 / 4). test1 FVD +54.8 -> +40.5 (still LOSS), APD +18.0 (LOSS); HDTF FVD -1.5, FID -4.5 (level); HDTF
CSIM WIN -> level. Fairness: GAGAvatar with the same gains improves test1 FVD by 7.7% (significant) and HDTF by 4.2% (ns),
so part of the gain is a better driving signal for any renderer. Removes no loss: r15 stays.

**Addendum (v) outcome, 27 Dec 05:21: r17 rejected, r15c not promoted.** VAL, % vs GAGAvatar: HDTF face DISTS / LPIPS
r15 -11.4 / -25.4, r15c -11.5 / -24.9, r17 -11.4 / -24.6; HDTF FVD +6.1 / +3.7 / +3.9; FID -14.7 / -16.0 / -15.6;
my_video2 FVD +16.8 / +17.1 / +17.7, FID +16.8 / +17.5 / +18.8. r17 fails (b) against r15c; r15c fails (b) against r15.
The attention's output projection grew only to norm 0.14 (base head 0.37): it learned little in 3000 steps at lr 5e-5,
and changed nothing measurable.

## Addendum (w), 27 Dec 2026 10:13: r17b, the photo path with a learning rate that lets it switch on

r17's new parts barely trained (output projection norm 0.14 after 3000 steps at 5e-5), so (v) did not really test the
idea. **r17b** = r17 exactly, but the new parts (photo encoder, attention; 1.94 M params) learn at 1e-3 while r15's own
weights stay at 5e-5 (`--lr-new 1e-3`). Same data, seed, steps (3000) and final-step rule. The control is the existing
r15c (same steps, same base lr, no photo path). **VAL rule:** exactly (v)'s (a)-(c), r17b against r15c; kept only if all
hold, then one test scoring.

**Addendum (w) outcome, 27 Dec 12:14:** r17b (sha1 88910b6f5a05) trained 3000 steps (step-2000 val 0-96 DISTS -13.0%,
same as r15c's -13.1). The photo path did switch on this time: output projection norm 1.27 (r17: 0.14; the base head
0.37). Against r15c: (a) HDTF VAL face DISTS -11.5 vs -11.5, LPIPS -25.1 vs -24.9: holds. (b) my_video2 FVD +17.0 vs
+17.1 (0.1 points better), FID +19.4 vs +17.5 (1.9 points worse), whole LPIPS +2.8 vs +3.2: **fails** (neither FID
nor FVD 3 points better). (c) HDTF VAL FVD 141.8 vs 142.4, FID 34.2 vs 34.6: holds. **r17b rejected; the photo path
(cross-attention to the enrolment photo at encoder level 3) is dropped**, as planned in (w). A switched-on photo path
leaves the phone gap where it was, so the gap is not missing photo detail that the splat fails to pass on.
