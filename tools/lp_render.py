"""LivePortrait (KwaiVGI, human base models) on a bench, as a mouth-quality reference.

    python -I tools/lp_render.py BENCH [BENCH ...] [--name liveportrait] [--driver-root ROOT]

Source = the bench's ref.png, driving = every frame of clip.mp4 (the real video), 256 px in, 512 px out, written
to BENCH/renders/v/<name>.avi like render.py's arms. The bench crops are already face-centred, so LivePortrait's
own cropper is not used. Motion is ABSOLUTE (LivePortrait's relative mode with the source itself as the anchor
frame: rotation, expression, scale and translation of each driving frame), which is right for self-reenactment
where the source is a frame of the same video. Stitching is applied as in LivePortrait's pipeline; no lip/eye
retargeting, no lip normalisation, no paste-back. Code: the LivePortrait modules in the teammate's tree
(read/import only); weights: /mnt/pasindu_drive/liveportrait_weights (research use, never redistributed).

Cross-reenactment benches (a cross.json: source person's ref.png, driver_frames of ROOT/<driver>/clip.mp4, 29 Dec 2026)
--matte (used for the 29 Dec three-way comparison): LivePortrait keeps the photo's real background while GAGAvatar and
ours draw on black, and std_score.py mattes only the REAL frames; so each output frame is matted to black with the
same MediaPipe multiclass selfie segmenter and threshold std_score.py uses on the real frames.

Cross benches use LivePortrait's own default, RELATIVE motion against the driver's first frame (its enrolment frame):
R = R_d R_d0^T R_s, exp = exp_s + exp_d - exp_d0, scale = s_s s_d / s_d0, t = t_s + t_d - t_d0 (z = 0), then stitching.
"""
import json
import argparse, sys, time
from pathlib import Path
import cv2, numpy as np, torch, yaml

LP = Path("/mnt/pasindu_drive/semface_paper/liveportrait")
W = Path("/mnt/pasindu_drive/liveportrait_weights")
sys.path.insert(0, str(LP))
from src.modules.appearance_feature_extractor import AppearanceFeatureExtractor  # noqa: E402
from src.modules.motion_extractor import MotionExtractor  # noqa: E402
from src.modules.warping_network import WarpingNetwork  # noqa: E402
from src.modules.spade_generator import SPADEDecoder  # noqa: E402
from src.modules.stitching_retargeting_network import StitchingRetargetingNetwork  # noqa: E402
from src.utils.camera import headpose_pred_to_degree, get_rotation_matrix  # noqa: E402


def load(dev):
    cfg = yaml.safe_load(open(LP / "src/config/models.yaml"))["model_params"]
    nets = {}
    for n, cls in [("appearance_feature_extractor", AppearanceFeatureExtractor), ("motion_extractor", MotionExtractor),
                   ("warping_module", WarpingNetwork), ("spade_generator", SPADEDecoder)]:
        m = cls(**cfg[n + "_params"])
        m.load_state_dict(torch.load(W / f"{n}.pth", map_location="cpu"))
        nets[n] = m.to(dev).eval()
    ck = torch.load(W / "stitching_retargeting_module.pth", map_location="cpu")
    st = StitchingRetargetingNetwork(**cfg["stitching_retargeting_module_params"]["stitching"])
    st.load_state_dict({k.replace("module.", "", 1): v for k, v in ck["retarget_shoulder"].items()})
    nets["stitching"] = st.to(dev).eval()
    return nets


def kp_info(nets, x):
    k = nets["motion_extractor"](x)
    b = x.shape[0]
    for a in ("pitch", "yaw", "roll"):
        k[a] = headpose_pred_to_degree(k[a]).reshape(b, 1)
    k["kp"] = k["kp"].reshape(b, -1, 3)
    k["exp"] = k["exp"].reshape(b, -1, 3)
    return k


def posed(k, R):
    x = k["scale"][..., None] * (k["kp"] @ R + k["exp"])
    x[:, :, :2] += k["t"][:, None, :2]
    return x


def stitch(nets, xs, xd):
    b, n = xs.shape[:2]
    d = nets["stitching"](torch.cat([xs.reshape(b, -1), xd.reshape(b, -1)], 1))
    xd = xd + d[:, :3 * n].reshape(b, n, 3)
    xd[..., :2] += d[:, 3 * n:3 * n + 2].reshape(b, 1, 2)
    return xd


def t256(frames, dev):
    x = np.stack([cv2.resize(f[..., ::-1], (256, 256), interpolation=cv2.INTER_AREA) for f in frames]).astype(np.float32) / 255
    return torch.from_numpy(x).permute(0, 3, 1, 2).to(dev)


def read_all(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    return frames


SEG_MODEL = Path.home() / ".cache/lightweight-model/selfie_multiclass_256x256.tflite"   # as std_score.py


def matter():
    import mediapipe as mp
    seg = mp.tasks.vision.ImageSegmenter.create_from_options(mp.tasks.vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(SEG_MODEL)), output_confidence_masks=True))

    def matte(rgb):                                 # std_score.py Scorer.matte, same rule
        m = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))).confidence_masks
        person = 1 - m[0].numpy_view().reshape(rgb.shape[:2])
        return (rgb * (person > 0.5)[..., None]).astype(np.uint8)
    matte.close = seg.close
    return matte


@torch.no_grad()
def run(bench, nets, dev, name, bs=16, driver_root=None, matte=None):
    src = cv2.imread(str(bench / "ref.png"))
    xs_img = t256([src], dev)
    f_s = nets["appearance_feature_extractor"](xs_img)
    ks = kp_info(nets, xs_img)
    Rs = get_rotation_matrix(ks["pitch"], ks["yaw"], ks["roll"])
    xs = posed(ks, Rs)
    cross = (bench / "cross.json").is_file()
    if cross:
        if driver_root is None:
            raise SystemExit(f"{bench}: a cross bench needs --driver-root")
        c = json.loads((bench / "cross.json").read_text())
        allf = read_all(driver_root / c["driver"] / "clip.mp4")
        frames = [allf[i] for i in c["driver_frames"]]
        k0 = kp_info(nets, t256([allf[0]], dev))
        R0 = get_rotation_matrix(k0["pitch"], k0["yaw"], k0["roll"])
    else:
        frames = read_all(bench / "clip.mp4")
    out = bench / "renders/v" / f"{name}.avi"
    out.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"FFV1"), 25.0, (512, 512))
    t0 = time.time()
    for i in range(0, len(frames), bs):
        x = t256(frames[i:i + bs], dev)
        kd = kp_info(nets, x)
        b = x.shape[0]
        Rd = get_rotation_matrix(kd["pitch"], kd["yaw"], kd["roll"])
        if cross:                                   # LivePortrait's default relative motion (docstring)
            k = dict(kp=ks["kp"].expand(b, -1, -1), exp=ks["exp"] + kd["exp"] - k0["exp"],
                     scale=ks["scale"] * kd["scale"] / k0["scale"], t=ks["t"] + kd["t"] - k0["t"])
            R = Rd @ R0.permute(0, 2, 1) @ Rs
        else:
            k = dict(kp=ks["kp"].expand(b, -1, -1), exp=kd["exp"], scale=kd["scale"], t=kd["t"].clone())
            R = Rd
        k["t"][:, 2] = 0
        xd = posed(k, R)
        xd = stitch(nets, xs.expand(b, -1, -1), xd)
        feat = nets["warping_module"](f_s.expand(b, -1, -1, -1, -1), kp_driving=xd, kp_source=xs.expand(b, -1, -1))["out"]
        img = nets["spade_generator"](feature=feat).clamp(0, 1)
        for o in (img.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8):
            if matte is not None:
                o = matte(o)
            w.write(np.ascontiguousarray(o[..., ::-1]))
    w.release()
    print(f"{bench.name}: {len(frames)} frames -> {out.name} in {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("benches", nargs="+", type=Path)
    ap.add_argument("--name", default="liveportrait")
    ap.add_argument("--driver-root", type=Path, default=None, help="cross benches: where <driver>/clip.mp4 lives")
    ap.add_argument("--matte", action="store_true", help="black background, as std_score.py does to the real frames")
    a = ap.parse_args()
    mt = matter() if a.matte else None
    dev = "cuda"
    nets = load(dev)
    for b in a.benches:
        run(b, nets, dev, a.name, driver_root=a.driver_root, matte=mt)
    if mt is not None:
        mt.close()             # explicitly: MediaPipe's own close at interpreter exit raises


if __name__ == "__main__":
    main()
