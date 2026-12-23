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
