"""Where does the head tilt come from? Compares, per person, three estimates of the same head rotation:
  mp      MediaPipe's rotation (what drives every model today)
  mp_crop MediaPipe on a square crop centred on the face (removes the off-centre perspective error)
  track   GAGAvatar's own tracker (what GAGAvatar was trained with)
on the enrolment photo and on a few driving frames. Tuning people only.
  python -I ref_calib.py <track cache> <bench dir...>"""
import sys, json, cv2, numpy as np
from pathlib import Path
sys.path[:0] = ["/mnt/pasindu_drive/semface", "/mnt/pasindu_drive/semface/third_party/diff-gaussian-rasterization-32d/build/lib.linux-x86_64-cpython-311"]
from semface.tracker.mediapipe_tracker import MediaPipeTracker
from semface.code.pose_utils import matrix_to_euler, orthonormalize
from semface.render.gagavatar import GAGAvatarRenderer
F = np.diag([-1., 1., -1.]); N = 5
tr = MediaPipeTracker(mode="image", smoothing=False); t = 0
def mp(im):
    global t; t += 40
    r = tr.process(np.ascontiguousarray(im), t); return r
def mp_crop(im, r):
    h, w = im.shape[:2]; L = r.landmarks[:, :2]*(w, h); c = (L.min(0)+L.max(0))/2; s = 2.0*(L.max(0)-L.min(0)).max()
    A = np.array([[512/s, 0, 256-c[0]*512/s], [0, 512/s, 256-c[1]*512/s]])
    return mp(cv2.warpAffine(im, A, (512, 512), flags=cv2.INTER_AREA))
def eul(r): return matrix_to_euler(orthonormalize(r.matrix[:3, :3]))
g = GAGAvatarRenderer(device="cuda:0", fp16=True, track_cache=sys.argv[1]); g.load(); g.cfg.keep_tracker = True; g._write_cache = lambda c: None
out = {}
for b in map(Path, sys.argv[2:]):
    cap = cv2.VideoCapture(str(b/"frontal.avi")); fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    ims = [cv2.cvtColor(cv2.imread(str(b/"ref.png")), cv2.COLOR_BGR2RGB)] + [fr[i] for i in np.linspace(0, len(fr)-1, N).round().astype(int)]
    rows = []
    for im in ims:
        r = mp(im); c = mp_crop(im, r); k, dt, _ = g.track(im)
        rows.append([eul(r), eul(c), matrix_to_euler(orthonormalize(F @ np.asarray(k["transform_matrix"], float)[:3, :3].T))])
        print(b.name, "ref " if len(rows) == 1 else "frame", *[np.round(x, 1) for x in rows[-1]], f"{dt:.0f}s", flush=True)
    a = np.array(rows); out[b.name] = a.tolist()
    print(b.name, "track-mp pitch: ref %+.1f frames %+.1f (sd %.1f) | track-crop: ref %+.1f frames %+.1f (sd %.1f)" % (
        a[0,2,1]-a[0,0,1], (a[1:,2,1]-a[1:,0,1]).mean(), (a[1:,2,1]-a[1:,0,1]).std(),
        a[0,2,1]-a[0,1,1], (a[1:,2,1]-a[1:,1,1]).mean(), (a[1:,2,1]-a[1:,1,1]).std()), flush=True)
Path(__file__).with_name("ref_calib.json").write_text(json.dumps(out))
