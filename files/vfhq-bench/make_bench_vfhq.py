"""One-camera benches for VFHQ-Test (FINAL_PROTOCOL.md addenda (g) and (h)), the clean test.

GAGAvatar's own VFHQ protocol (its paper, A.2): 50 frames sampled uniformly from each test clip, the FIRST frame is the
source photo and the rest drive. We follow it: frames round(linspace(0, n-1, 50)) of the clip, frame 0 first.
The head crop is fixed per clip from MediaPipe on frame 0 (hdtf_common.square_crop, as make_bench.py does).

    python make_bench_vfhq.py <vfhq root> <out>
    <vfhq root>   whatever was copied from the download: archives (zip/tar/7z/rar, unpacked with bsdtar into
                  <root>/_extracted/), folders of frame images, or video files, at any depth
    <out>/<clip>/clip.mp4    the 50 frames, cropped (x264 crf 10, yuv444p, 25 fps); frame 0 = the source photo
    <out>/<clip>/ref.png, meta.json   as make_bench.py writes them; drive.npz is added by tools/video_to_kp.py
    <out>/_skipped.txt       clips left out, with the reason (no face on the first frame, unreadable)

The downloaded files are data: nothing in them is executed; archives are unpacked by bsdtar, which refuses absolute
paths and '..' by default.
"""
import json, os, re, subprocess, sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hdtf-bench"))
from hdtf_common import square_crop  # noqa: E402
from semface.tracker.mediapipe_tracker import MediaPipeTracker  # noqa: E402

FF = "/mnt/pasindu_drive/ffmpeg/bin/ffmpeg"
BSDTAR = "/mnt/pasindu_drive/miniconda3/bin/bsdtar"
N_FRAMES, FPS = 50, 25.0
IMG = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
VID = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ARC = (".zip", ".tar", ".tgz", ".tar.gz", ".7z", ".rar")


def natural(p):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


# VFHQ-Test ships the 512x512 ground-truth frames (Interval1_512x512_LANCZOS4.zip) next to degraded 128 px copies made
# for super-resolution (Interval5_BlindLR_128x128_...zip) and the scripts that make them: only the 512 archive is a test
# clip source (FINAL_PROTOCOL.md addendum (h)); the scripts are never run.
ARCHIVE_MATCH = os.environ.get("VFHQ_ARCHIVE_MATCH", "512x512")


def unpack(root):
    ex = root / "_extracted"
    for a in sorted(p for p in root.rglob("*") if p.is_file() and p.name.lower().endswith(ARC) and ex not in p.parents):
        if ARCHIVE_MATCH not in a.name:
            print(f"ignoring {a.name} (not a {ARCHIVE_MATCH} archive)", flush=True)
            continue
        dest = ex / re.sub(r"[^A-Za-z0-9_.-]", "_", a.name)
        if (dest / ".done").is_file():
            continue
        dest.mkdir(parents=True, exist_ok=True)
        print(f"unpacking {a.relative_to(root)} -> {dest.relative_to(root)}", flush=True)
        subprocess.run([BSDTAR, "-xf", str(a), "-C", str(dest)], check=True)
        (dest / ".done").touch()


def find_clips(root):
    """[(name, kind, path)]: a folder holding >= 10 frame images is one clip; so is each video file."""
    clips = []
    for d in sorted(p for p in [root, *root.rglob("*")] if p.is_dir()):
        if d.name.startswith("__MACOSX"):
            continue
        imgs = [f for f in d.iterdir() if f.is_file() and f.suffix.lower() in IMG]
        if len(imgs) >= 10:
            clips.append((d.name, "frames", d))
        for f in d.iterdir():
            if f.is_file() and f.suffix.lower() in VID:
                clips.append((f.stem, "video", f))
    return clips


def read_frames(kind, path):
    """(n, get(i) -> RGB) for a clip."""
    if kind == "frames":
        files = sorted((f for f in path.iterdir() if f.is_file() and f.suffix.lower() in IMG), key=natural)
        return len(files), lambda i: cv2.cvtColor(cv2.imread(str(files[i])), cv2.COLOR_BGR2RGB)
    cap = cv2.VideoCapture(str(path)); n = int(cap.get(7))

    def get(i):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = cap.read()
        return cv2.cvtColor(f, cv2.COLOR_BGR2RGB) if ok else None
    return n, get


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    unpack(root)
    clips = find_clips(root)
    ids, skipped = {}, []
    tr = MediaPipeTracker(mode="image", smoothing=False)
    for name, kind, path in clips:
        cid = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        while cid in ids:                                   # same folder name twice: prefix the parent
            cid = re.sub(r"[^A-Za-z0-9_.-]", "_", path.parent.name) + "__" + cid
        ids[cid] = path
        d = out / cid
        if (d / "meta.json").is_file():
            continue
        try:
            n, get = read_frames(kind, path)
            idx = sorted({int(round(x)) for x in np.linspace(0, n - 1, N_FRAMES)})
            ref = get(0)
            if ref is None:
                raise ValueError("first frame unreadable")
            res = tr.process(ref, 0)
            if res.landmarks is None:
                raise ValueError("no face found on the first frame")
            h, w = ref.shape[:2]
            lm = res.landmarks[:, :2] * (w, h)
            x0, y0, side = square_crop(h, w, float(lm[:, 0].mean()), float(lm[:, 1].mean()), float(np.ptp(lm[:, 1])))
            frames = [ref] + [get(i) for i in idx[1:]]
            if any(f is None or f.shape[:2] != (h, w) for f in frames):
                raise ValueError("a sampled frame is unreadable or a different size")
        except Exception as e:                              # noqa: BLE001 -- listed and left out for every arm alike
            skipped.append(f"{cid}\t{e}")
            print(f"SKIP {cid}: {e}", flush=True)
            continue
        d.mkdir(parents=True, exist_ok=True)
        p = subprocess.Popen([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{side}x{side}",
                              "-r", f"{FPS}", "-i", "-", "-c:v", "libx264", "-crf", "10", "-preset", "medium",
                              "-threads", "4", "-pix_fmt", "yuv444p", str(d / "clip.mp4")], stdin=subprocess.PIPE)
        for f in frames:
            p.stdin.write(cv2.cvtColor(f[y0:y0 + side, x0:x0 + side], cv2.COLOR_RGB2BGR).tobytes())
        p.stdin.close(); p.wait()
        cv2.imwrite(str(d / "ref.png"), cv2.cvtColor(ref[y0:y0 + side, x0:x0 + side], cv2.COLOR_RGB2BGR))
        json.dump({"capture": cid, "vfhq_name": name, "source": str(path), "kind": kind, "n_source_frames": n,
                   "sampled_source_frames": idx, "front": "v", "ref_frame": 0, "crop": [x0, y0, side], "fps": FPS,
                   "cameras": {"v": {"yaw": 0.0, "pitch": 0.0}}}, open(d / "meta.json", "w"), indent=1)
        print(f"{cid}: {n} frames -> {len(idx)} sampled, crop {side}px of {w}x{h}", flush=True)
    tr.close()
    (out / "_skipped.txt").write_text("".join(s + "\n" for s in skipped))
    print(f"clips found {len(clips)}, benches {len(list(out.glob('*/meta.json')))}, skipped {len(skipped)}", flush=True)


if __name__ == "__main__":
    main()
