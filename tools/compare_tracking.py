"""Score aligned faces and write a silent original / baseline / candidate preview."""
import argparse
import sys
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch

root = Path('/mnt/pasindu_drive')
sys.path[:0] = [str(root / 'semface'), str(Path(__file__).resolve().parents[1])]
from semface.tracker.mediapipe_tracker import MediaPipeTracker
from lite.third_party.dists import DISTS


def main():
    parser = argparse.ArgumentParser(description="Compare two reference|render videos to the original")
    parser.add_argument("drive")
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("out")
    parser.add_argument("--source", help="override source video path stored in drive")
    parser.add_argument("--events", type=int, nargs="*", default=[], help="additional zero-based frames")
    parser.add_argument("--lip-metrics", action="store_true",
                        help="report aperture errors separately for small, medium and wide openings")
    args = parser.parse_args()
    drive = np.load(args.drive)
    n = len(drive["pose"])
    frames = [i for i in args.events if 0<=i<n]
    sample = sorted(set(range(0,n,4)) | set(frames))
    clips = [args.source or str(drive["video"]),args.baseline,args.candidate]
    aps, aligned = [], []
    coords = np.indices((192,192),dtype=np.float32)
    mask = np.clip((1 - np.sqrt(((coords[0]-96)/73)**2+((coords[1]-96)/70)**2))*12,0,1)[..., None]
    for j, clip in enumerate(clips):
        cap = cv2.VideoCapture(str(clip))
        tracker = MediaPipeTracker(mode='image', smoothing=False)
        apertures, crops = {}, {}
        for i in range(n):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError((clip,i))
            if i not in sample:
                continue
            if j:
                frame = frame[:,frame.shape[1]//2:]
            rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            result = tracker.process(rgb, round(i*1000/float(drive["fps"])))
            if result.landmarks is None:
                continue
            h,w = rgb.shape[:2]
            lm = (result.landmarks[:,:2]*(w,h)).astype(np.float32)
            def dist(a,b): return np.linalg.norm(lm[a]-lm[b])
            eyes = 0.5*(dist(159,145)/dist(33,133)+dist(386,374)/dist(362,263))
            mouth = dist(13,14)/dist(78,308)
            apertures[i] = (eyes,mouth)
            a,b = lm[[33,263]]
            eye_axis = b-a
            third = (a+b)/2 + 0.5*np.array([-eye_axis[1],eye_axis[0]],np.float32)
            transform = cv2.getAffineTransform(np.float32([a,b,third]),np.float32([[51,70],[141,70],[96,115]]))
            crop = cv2.warpAffine(rgb,transform,(192,192))
            crops[i] = np.rint(crop*mask).astype(np.uint8)
        tracker.close()
        cap.release()
        aps.append(apertures)
        aligned.append(crops)
    available = sorted(set.intersection(*(set(x) for x in aligned)))
    print('paired',len(available),'of',len(sample))
    print('event eye,mouth',[(i, [tuple(round(v,3) for v in a[i]) if i in a else None for a in aps]) for i in frames])
    if not available:
        raise RuntimeError("No jointly detected faces to score")
    values = np.asarray([[a[i] for i in available] for a in aps])
    print("MAE eyes/mouth", np.abs(values[1:]-values[0]).mean(axis=1))
    if args.lip_metrics:
        aperture_error = values[1:, :, 1] - values[0, :, 1]
        for name, low, high in (("small", 0, .035), ("medium", .035, .08),
                                ("wide", .08, np.inf)):
            rows = (values[0, :, 1] >= low) & (values[0, :, 1] < high)
            if rows.any():
                error = aperture_error[:, rows]
                print("lip aperture", name, int(rows.sum()), "MAE",
                      np.abs(error).mean(axis=1), "bias", error.mean(axis=1))
    for i in frames:
        lm = drive["face_landmarks"][i]
        print("geometry, original jaw, corrected jaw, projected gap",i,drive["geometry"][i,0],
              drive["original_jaw"][i,0],drive["expression_code"][i,100],
              np.linalg.norm(lm[10]-lm[14])/np.linalg.norm(lm[8]-lm[12]))
    scores = []
    with torch.inference_mode():
        device='cuda:0'
        d=DISTS().eval().to(device)
        l=lpips.LPIPS(net='alex',verbose=False).eval().to(device)
        def batch(j, indices):
            return torch.tensor(np.stack([aligned[j][i] for i in indices]),device=device).permute(0,3,1,2).float()/255
        for j in (1,2):
            items=[]
            for lo in range(0,len(available),8):
                indices=available[lo:lo+8]
                a,b=batch(0,indices),batch(j,indices)
                items += list(zip(d(a,b,batch_average=False).cpu().flatten().tolist(), l(a,b,normalize=True).cpu().flatten().tolist()))
            scores.append(np.array(items))
    yaw=np.abs(drive['pose'][available,0])
    for low, high in [(0,17),(17,30),(30,90)]:
        keep=(yaw>=low)&(yaw<high)
        if not keep.any(): continue
        print('band',low,high,int(keep.sum()),[a[keep].mean(0).round(4).tolist() for a in scores])
    print("overall DISTS LPIPS", np.mean(scores,axis=1))
    caps = [cv2.VideoCapture(str(f)) for f in clips]
    side = int(caps[2].get(cv2.CAP_PROP_FRAME_HEIGHT))
    header = 32
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                             float(drive["fps"]), (3 * side, side + header))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open {args.out} for writing")
    for i in range(n):
        source, old, new = [capture.read()[1] for capture in caps]
        h, w = source.shape[:2]
        scale = side / max(h, w)
        small = cv2.resize(source, None, fx=scale, fy=scale, interpolation=(
            cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC))
        h, w = small.shape[:2]
        panel = np.full((side + header, 3 * side, 3), 20, np.uint8)
        x, y = (side - w) // 2, header + (side - h) // 2
        panel[y:y+h, x:x+w] = small
        for column, comparison in enumerate((old, new), start=1):
            portrait = comparison[:, comparison.shape[1]//2:]
            tile = cv2.resize(portrait, (side, side), interpolation=(
                cv2.INTER_AREA if portrait.shape[0] > side else cv2.INTER_CUBIC))
            panel[header:, column*side:(column+1)*side] = tile
        for column, label in enumerate(("Original", "Baseline", "Candidate")):
            cv2.putText(panel, label, (column*side+12, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        .56, (240,240,240), 1, cv2.LINE_AA)
        writer.write(panel)
    writer.release()
    for c in caps:
        c.release()


if __name__ == "__main__":
    main()
