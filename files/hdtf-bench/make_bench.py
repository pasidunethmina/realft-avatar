"""One-camera benches for the HDTF TEST speakers (FINAL_PROTOCOL.md, 22 Dec addendum).

<out>/<speaker>/clip.mp4  frame 0 = the reference (most frontal in the first 10 s), then the 20 s from the clip's middle,
                          all cropped to one square around the head (x264 crf 10)
<out>/<speaker>/ref.png, meta.json   as video_check.sh writes them; then drive.npz by tools/video_to_kp.py
"""
import json, os, subprocess, sys
from pathlib import Path
import cv2
from hdtf_common import choose_ref, square_crop

FF = "/mnt/pasindu_drive/ffmpeg/bin/ffmpeg"
split = json.loads(Path(__file__).with_name("split.json").read_text())
out = Path(sys.argv[1]); only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
sel = split[os.environ.get("SET", "test")]                    # SET=val: the VAL speakers
if isinstance(sel, list):   # val is stored as names only: each speaker's first raw clip (26 Dec 2026)
    sel = {s: str(sorted(Path("/mnt/pasindu_drive/hdtf_raw").glob(f"{s}*_0.mp4"))[0]) for s in sel}
for s, f in sel.items():
    if only and s not in only:
        continue
    d = out / s
    if (d / "meta.json").is_file():
        continue
    d.mkdir(parents=True, exist_ok=True)
    ri, ref, cx, cy, fh = choose_ref(f)
    cap = cv2.VideoCapture(f); n, fps = int(cap.get(7)), cap.get(5)
    h, w = ref.shape[:2]; x0, y0, side = square_crop(h, w, cx, cy, fh)
    start, length = n // 2, int(round(20 * fps))
    p = subprocess.Popen([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{side}x{side}", "-r", f"{fps}",
                          "-i", "-", "-c:v", "libx264", "-crf", "10", "-preset", "medium", "-threads", "4", "-pix_fmt", "yuv444p", str(d / "clip.mp4")],
                         stdin=subprocess.PIPE)
    c = lambda rgb: cv2.cvtColor(rgb[y0:y0 + side, x0:x0 + side], cv2.COLOR_RGB2BGR)
    p.stdin.write(c(ref).tobytes()); cv2.imwrite(str(d / "ref.png"), c(ref))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start); k = 0
    while k < length:
        ok, fr = cap.read()
        if not ok:
            break
        p.stdin.write(fr[y0:y0 + side, x0:x0 + side].tobytes()); k += 1
    p.stdin.close(); p.wait(); cap.release()
    json.dump({"capture": s, "source": f, "front": "v", "ref_frame": 0, "ref_source_frame": ri, "window": [start, start + k],
               "crop": [x0, y0, side], "fps": fps, "cameras": {"v": {"yaw": 0.0, "pitch": 0.0}}}, open(d / "meta.json", "w"), indent=1)
    print(f"{s}: ref frame {ri}, window {start}-{start + k} ({k} frames), crop {side}px", flush=True)
