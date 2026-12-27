# coding: utf-8
"""Build the Windows laptop speed kit (RTX 4050) -> ~/kit_4050/ and ~/kit_4050.zip.

Private to the user's own laptop: it contains SemFace's renderer code and student weights (teammate's, used read-only,
not for publishing) and GAGAvatar's weights (FLAME: academic licence). Only an HDTF VALIDATION speaker's face is
included (no test person, not the user's face). GAGAvatar's face tracker is NOT included: the face ships with its
tracking result, so the laptop needs no tracker.

    LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl /mnt/pasindu_drive/semface/.venv-train/bin/python -I \\
        tools/kit4050/make_kit.py
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEM = Path("/mnt/pasindu_drive/semface")
OUT = Path.home() / "kit_4050"
REF = "AdamSchiff"
IGN = shutil.ignore_patterns("__pycache__", "*.pyc", ".git", ".pytest_cache", "build", "*.egg-info", "*.so", "GAGAvatar_track")

sys.path[:0] = [str(ROOT), str(SEM), str(SEM / "third_party/diff-gaussian-rasterization-32d/build/lib.linux-x86_64-cpython-311")]


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "repo/third_party").mkdir(parents=True)
    shutil.copytree(SEM / "semface", OUT / "repo/semface", ignore=IGN)
    shutil.copytree(SEM / "third_party/GAGAvatar/gagavatar", OUT / "repo/third_party/GAGAvatar/gagavatar", ignore=IGN)
    for f in ("LICENSE", "README.md"):
        shutil.copy(SEM / "third_party/GAGAvatar" / f, OUT / "repo/third_party/GAGAvatar" / f)
    (OUT / "repo/third_party/GAGAvatar/assets").mkdir()
    for f in ("GAGAvatar.pt", "FLAME_with_eye.pt"):
        shutil.copy(SEM / "third_party/GAGAvatar/assets" / f, OUT / "repo/third_party/GAGAvatar/assets" / f)
    shutil.copytree(SEM / "third_party/diff-gaussian-rasterization-32d", OUT / "repo/third_party/diff-gaussian-rasterization-32d", ignore=IGN)
    (OUT / "repo/weights/refiner").mkdir(parents=True)
    shutil.copy(SEM / "weights/refiner/student_base.pt", OUT / "repo/weights/refiner/student_base.pt")
    (OUT / "repo/weights/arkit_to_flame").mkdir(parents=True, exist_ok=True)          # for local_renderer.py
    shutil.copy(SEM / "weights/arkit_to_flame/gagavatar_synth_v3d.npz", OUT / "repo/weights/arkit_to_flame/gagavatar_synth_v3d.npz")
    (OUT / "weights").mkdir()
    # re-save with Linux Path objects in its metadata turned into text: Windows cannot unpickle PosixPath
    import torch, pathlib
    def _plain(o):
        if isinstance(o, pathlib.PurePath): return str(o)
        if isinstance(o, dict): return {k: _plain(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return type(o)(_plain(v) for v in o)
        return o
    for name, src in (("r10", "r10/chosen.pt"), ("r13", "r13/final.pt"), ("r15", "r15/final.pt")):   # local_renderer.py's Model menu
        torch.save(_plain(torch.load(Path.home() / "lite_runs/realft" / src, map_location="cpu", weights_only=False)),
                   OUT / f"weights/{name}.pt")
    hub = Path.home() / ".cache/torch/hub"
    (OUT / "torch_home/hub").mkdir(parents=True)
    shutil.copytree(hub / "facebookresearch_dinov2_main", OUT / "torch_home/hub/facebookresearch_dinov2_main", ignore=IGN)
    if (hub / "trusted_list").is_file():
        shutil.copy(hub / "trusted_list", OUT / "torch_home/hub/trusted_list")
    (OUT / "site_extras").mkdir()
    (OUT / "site_extras/PUT_PREBUILT_RASTERIZER_HERE.txt").write_text(
        "If you have a Windows build of the rasterizer (the folder diff_gaussian_rasterization_32d from the SemFace "
        "4060 kit's site_extras), put that whole folder here. setup.ps1 then skips compiling it.\n")

    # the face: tracking result + 60 real driving frames as FLAME parameters (as train_realft.py's Person does)
    import cv2
    import torch
    from semface.code.arkit_to_flame import ArkitToFlame
    from semface.render.gagavatar import track_cache_key
    import importlib.util
    spec = importlib.util.spec_from_file_location("mvrender", ROOT / "files/multiview-bench/render.py")
    mv = importlib.util.module_from_spec(spec); spec.loader.exec_module(mv)
    d = Path.home() / "hdtf_realft" / REF
    ref = cv2.cvtColor(cv2.imread(str(d / "ref.png")), cv2.COLOR_BGR2RGB)
    cache = torch.load(Path.home() / "hdtf_realft/.track_all.pt", map_location="cpu", weights_only=False)
    (OUT / "refs").mkdir()
    torch.save(cache[track_cache_key(ref)], OUT / "refs" / f"{REF}_tracked.pt")
    with np.load(d / "drive.npz") as z:
        drive = dict(z)
    gp = ArkitToFlame.load(SEM / "weights/arkit_to_flame/gagavatar_synth_v3d.npz")(drive["blend"], drive["pose"])["global_pose"]
    gp = mv.apply_calibration(gp, np.load(d / "calib.npy"))
    e = drive["expression_code"]
    np.savez(OUT / "refs" / f"{REF}_frames.npz", expression=e[:, :100], jaw_pose=e[:, 100:103], eye_pose=e[:, 103:109], global_pose=gp)

    for f in ("bench_4050.py", "setup.ps1", "build_rasterizer.ps1", "run.ps1", "run_local.ps1", "requirements.txt", "README.md"):
        shutil.copy(HERE / f, OUT / f)
    shutil.copy(HERE.parents[1] / "callapp/local_renderer.py", OUT / "local_renderer.py")      # RealFT Call, faces drawn here
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 2**20
    print(f"kit: {OUT} ({size:.0f} MB)")
    zp = OUT.with_suffix(".zip")
    zp.unlink(missing_ok=True)
    shutil.make_archive(str(OUT), "zip", OUT.parent, OUT.name)
    print(f"zip: {zp} ({zp.stat().st_size / 2**20:.0f} MB)")


if __name__ == "__main__":
    main()
