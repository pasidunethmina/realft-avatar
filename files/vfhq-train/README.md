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
