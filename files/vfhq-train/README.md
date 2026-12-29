# VFHQ training subset (approved by the user 27 Dec 2026)

The user approved downloading a VFHQ training subset (about 20-30 GB) and training on it, to close the phone-clip
gap that every idea using only studio + HDTF data left open (RESULTS.md, r11-r17b). VFHQ is GAGAvatar's own kind of
training data: in-the-wild interview video. Licence: non-commercial research only, never redistributed.

**Source.** VFHQ's official meta_info (170 MB; video id, frame range, face boxes/landmarks per clip), downloaded by
the user from the official project page (liangbinxie.github.io/projects/vfhq) and uploaded to
/mnt/pasindu_drive/vfhq_train/. Not the third-party Hugging Face copy. The clips' source videos are fetched from
YouTube with yt-dlp on the server, as for HDTF (tools/fetch_hdtf.py); some may be offline.

**Keeping test people out** (`tools/identity_guard.py`, guard.npz): ArcFace w600k_r50 fingerprints, as std_score.py's
CSIM, of all 77 people the models are tested or selected on (20 HDTF test + 4 HDTF val speakers, 49 VFHQ-Test clips,
4 phone clips), 6 frames each, 461 fingerprints. A candidate clip is fingerprinted on 6 frames, every face in each
frame, and dropped if any cosine reaches 0.3. Also dropped: any clip from a YouTube video that a VFHQ-Test clip
came from. Controls (27 Dec): an HDTF test speaker's other video 0.949 and matric_comparison.mp4 0.991 (both
dropped); three HDTF training speakers 0.162-0.207 (kept).

**First guard round (27 Dec, 173 clips):** 2 dropped, both the same person as a VFHQ-Test clip filmed in a
*different* YouTube video (cosine 0.90 and 0.65), so the video-id rule alone would have let them in. The other 171
scored at most about 0.25.

**Prep pilot (27 Dec, 2 clips):** tools/prep_hdtf.py --ref-frac 0.33 --frames 30 gave 29/29 real targets per clip
(ECC alignment accepted 19 and 25), 116 teacher-only side views each, about 3 min per clip per lane;
tools/prep_hdtf_full.py accepted all 58 whole-frame targets. Real frame, GAGAvatar render and overlay checked by eye:
no ghosting. Memory per training person about 15 MB (full splat), so 450 more people cost about 7 GB of RAM.

**Pipeline:** files/vfhq-train/r18_chain.sh (guard -> prep in 8 lanes -> whole-frame targets -> one merged
tracking cache -> r18 -> VAL scoring against r15), rule registered in FINAL_PROTOCOL addendum (x).

**Prep failure, 27 Dec (my error):** with 8 prep lanes on GPU 0 the lanes ran out of GPU memory (each lane needs up
to about 4.3 GB at peak: 2.5 GB for the prep plus up to 1.8 GB for its tracker child), so 156 of 169 clips in the
first pass failed. The prep discarded the tracker's error message, so it showed only as "exit status 1". Fixed:
tools/prep_hdtf.py now reports the tracker's last error line; the chain was restarted with 5 lanes and retries every
kept clip without finished data. Nothing was lost except time (about 3 hours).
**Prep too slow, 27 Dec (fixed):** at 5 lanes the prep did only 0.7 clips/min, because every lane's tracker
(video_to_kp.py --track-ref) used the shared default cache, ~/.cache/lightweight-model/gagavatar_track.pt
(2.3 GB), loading and saving it whole under one lock, so the lanes tracked one at a time (6 min per clip).
tools/prep_hdtf.py now gives each lane's tracker the lane's own cache (.track_<k>.pt in the output folder), which
also lets the prep's own track() of the same reference hit the cache: about 2.5 clips/min.

### Training load too slow, 27 Dec (fixed)

r18's first try spent 15 min loading without a single step. `GAGAvatarRenderer.track()` re-reads the whole
tracking cache on every call, and the merged r18 cache (`.track_all18.pt`, 875 entries) is 3.7 GB, so each
person took ~16 s (~4 h for 877 people). `train_realft.py` now reads the cache once and serves copies from
memory (same tracked dicts, so training is unchanged). Try 2 loaded 877 people (324,680 samples; 1 cache
miss, tracked on the spot) in about 3 min. Stopping try 1 also ended the chain's step-2000 guard, so
`r18_guard.sh` re-applies the same rule to try 2.
