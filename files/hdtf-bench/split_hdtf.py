"""Split HDTF speakers (hdtf_raw) into TEST / VAL / TRAIN, once, seeded. Writes split.json.

TEST and VAL come only from speakers no model of ours has seen: not among the 224 HDTF speakers whose
GAGAvatar renders trained the base student (and SemFace's refiner: semface_data/refiner_tracked/train),
and not among the 40 speakers of the 14 Dec real-frame probe (real_data/split.json train).
One clip per speaker: the longest. TEST speakers must NEVER be trained on or used to choose a model.
"""
import json, random, re
from pathlib import Path
import cv2

RAW = Path("/mnt/pasindu_drive/hdtf_raw")
def spk(name):
    n = re.sub(r"^(RD_|WDA_|WRA_)", "", name); n = re.sub(r"__ref.*|\.mp4$|\.pt$", "", n); n = re.sub(r"_\d+$", "", n)
    return n if n.startswith("Radio") else re.sub(r"\d+$", "", n)

clips = {}
for f in sorted(RAW.rglob("*.mp4")):
    c = cv2.VideoCapture(str(f)); n, fps, h = int(c.get(7)), c.get(5), int(c.get(4)); c.release()
    clips.setdefault(spk(f.name), []).append({"file": str(f), "frames": n, "fps": fps, "height": h})
seen = {spk(p.name) for p in Path("/mnt/pasindu_drive/semface_data/refiner_tracked/train").iterdir()
        if re.match(r"(RD|WDA|WRA)_", p.name)}
seen |= {spk(x) for x in json.loads(Path("/home/pasindu/real_data/split.json").read_text())["train"]}
ok = lambda s: max(c["frames"] / c["fps"] for c in clips[s]) >= 40        # >= 40 s: a reference + a 20 s window
pool = sorted(s for s in clips if s not in seen and ok(s))
rng = random.Random(20261222)
test = sorted(rng.sample(pool, 20)); rest = [s for s in pool if s not in test]
val = sorted(rng.sample(rest, 4))
train = sorted(s for s in clips if s not in test and s not in val)
pick = lambda s: max(clips[s], key=lambda c: c["frames"] / c["fps"])["file"]
out = {"seed": 20261222, "n_speakers": len(clips), "unseen_pool": pool,
       "test": {s: pick(s) for s in test}, "val": {s: pick(s) for s in val}, "train": {s: pick(s) for s in train}}
Path(__file__).with_name("split.json").write_text(json.dumps(out, indent=1))
print(f"{len(clips)} speakers, {len(seen & set(clips))} seen, unseen pool {len(pool)}; test {len(test)}, val {len(val)}, train {len(train)}")
print("test:", test); print("val:", val)
