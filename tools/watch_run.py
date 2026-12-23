# coding: utf-8
"""Watch a training run so nobody has to tail a log.

This is a script, not an AI agent, on purpose. Everything it reports is a
deterministic read of `log.jsonl`, `config.json` and the eval JSONs: the same
checks that were being done by hand, written down once. A script costs nothing
per check, survives a closed terminal, and gives the same answer twice -- all
three matter for something you want to glance at rather than interrogate.

It does four things:

  1. Reports progress, throughput and ETA.
  2. Flags the three failure modes this project has actually hit:
     plateau-then-drift, a widening yaw spread, and an adversarial term that
     never trains.
  3. When the run ends, scores `best.pt` with `eval3d.py` by itself.
  4. Diffs that score against a named baseline and states whether the change
     being tested helped, hurt, or landed inside noise.

Everything is written to `STATUS.md` inside the run directory, so there is one
file to open regardless of how many runs are going.

Usage
-----
    # one look, right now
    python tools/watch_run.py --run /mnt/pasindu_drive/lite_runs/gaga3d_m256_gan

    # watch until it finishes, then score and compare, unattended
    setsid nohup python tools/watch_run.py \
        --run /mnt/pasindu_drive/lite_runs/gaga3d_m256_gan \
        --baseline /mnt/pasindu_drive/after_finetune/eval3d_m256.json \
        --follow --eval-on-finish > /dev/null 2>&1 &

A caveat worth keeping in view: the noise threshold below is a stated
assumption, not a measurement. Nobody has yet trained the same configuration
twice to find out how much two identical runs differ. Until that exists, a
difference smaller than the threshold means "not shown", not "no effect".
"""

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# A DISTS difference smaller than this is not reported as a win or a loss.
# Chosen to sit just above the drift seen between neighbouring validations of
# one run; it is a placeholder for a real repeat-run variance estimate.
NOISE_DISTS = 0.0010
NOISE_LPIPS = 0.0020
# High-frequency placement correlation (RESULTS.md 4e). Noisier than DISTS
# because high-frequency maps are noisy, so the band is wider.
NOISE_HFCORR = 0.0100

# `hinge_d_loss` scores this when the discriminator cannot separate real from
# fake at all. Verified empirically with an untrained discriminator: 3.9995 for
# two heads. One head per term, two terms when both GANs are on.
IGNORANCE_PER_TERM = 2.0


# ---------------------------------------------------------------- reading


def read_rows(run):
    """Split log.jsonl into training rows and validation rows."""
    path = os.path.join(run, "log.jsonl")
    train, val = [], []
    if not os.path.exists(path):
        return train, val
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue          # a half-written final line
            (val if "val_l1" in r else train).append(r)
    return train, val


def read_config(run):
    path = os.path.join(run, "config.json")
    if not os.path.exists(path):
        return {}
    try:
        return json.load(open(path))
    except json.JSONDecodeError:
        return {}


def alive(run):
    """Is a trainer still working on this run directory?

    Matching on the output path rather than the script name, so two runs of the
    same script do not read as one.
    """
    try:
        out = subprocess.run(["pgrep", "-af", r"^[^ ]*python[^ ]* .*tools/(train3d|train_real_lips)\.py "],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return False
    return any(f" --out {run.rstrip('/')} " in line + " " for line in out.splitlines())


# ---------------------------------------------------------------- checks


def fmt_eta(seconds):
    if seconds is None or seconds <= 0:
        return "-"
    h, rem = divmod(int(seconds), 3600)
    m = rem // 60
    return f"{h}h{m:02d}m" if h else f"{m}m"


def progress(cfg, train, running):
    """Step, throughput and time left."""
    if not train:
        return {"text": "no training rows logged yet"}
    last = train[-1]
    total = cfg.get("steps") or 0
    ips = last.get("ips") or 0.0
    batch = cfg.get("batch") or 1
    sps = ips / batch if batch else 0.0
    left = (total - last["step"]) / sps if (sps and total) else None
    pct = 100.0 * last["step"] / total if total else 0.0
    return {
        "step": last["step"], "total": total, "pct": pct,
        "ips": ips, "eta": fmt_eta(left) if running else "-",
        "text": (f"step {last['step']:,}/{total:,} ({pct:.0f}%)  "
                 f"{ips:.1f} img/s  eta {fmt_eta(left) if running else 'finished'}"),
    }


def val_health(val):
    """Best validation, and whether the run has stopped improving.

    The failure this catches is real and already cost this project a run: a
    model that bottoms out early, drifts for tens of thousands of steps, and
    overwrites the good weights.
    """
    if not val:
        return {"text": "no validation yet", "flag": None}
    best = min(val, key=lambda r: r["val_l1"])
    cur = val[-1]
    since = cur["step"] - best["step"]
    drift = 100.0 * (cur["val_l1"] - best["val_l1"]) / best["val_l1"]
    flag = None
    if since >= 10000 and drift > 5.0:
        flag = (f"PLATEAU: best was {since:,} steps ago and val is {drift:+.1f}% "
                f"off it. More steps are not buying anything.")
    elif since >= 6000:
        flag = (f"watch: no new best for {since:,} steps "
                f"(current {drift:+.1f}% off best).")
    return {
        "best": best["val_l1"], "best_step": best["step"],
        "cur": cur["val_l1"], "cur_step": cur["step"],
        "since": since, "drift": drift, "flag": flag,
        "text": (f"best {best['val_l1']:.4f} at step {best['step']:,}; "
                 f"now {cur['val_l1']:.4f} at {cur['step']:,} ({drift:+.1f}%)"),
    }


def flow_health(val):
    """Is the predicted flow actually approaching the teacher's geometry?

    val_l1 cannot see this.  A run supervised on flow can improve its pixel
    loss while the flow itself stays wrong -- that is exactly how the
    edge-refinement run fooled a pixel-only reading.  Scale, for judging the
    number: a perfect flow scores 0.30 px (the rasteriser's own precision at
    kernel scale 0.35), no warp at all scores 8.6-16.3 px depending on yaw,
    and the unsupervised baseline (gaga3d_m256/last.pt) scores 13.43 px
    overall -- 8.35 / 13.21 / 18.99 across the three bands -- measured through
    this same validate() path, so the comparison is one metric, not two.
    """
    rows = [r for r in val if "val_flow_px" in r]
    if not rows:
        # Distinguish "no validation yet" from "this run is not flow-supervised":
        # reading the second where the first is true would be a false negative.
        if not val:
            return {"text": "no validation yet", "flag": None}
        return {"text": "not supervised on flow (no val_flow_px).", "flag": None}
    best = min(rows, key=lambda r: r["val_flow_px"])
    cur = rows[-1]
    first = rows[0]
    moved = cur["val_flow_px"] - first["val_flow_px"]
    flag = None
    if len(rows) >= 3 and moved > -0.5:
        flag = (f"FLOW NOT LEARNING: {first['val_flow_px']:.2f} px at step "
                f"{first['step']:,} -> {cur['val_flow_px']:.2f} px at "
                f"{cur['step']:,}. The supervision is not taking.")
    elif cur["val_flow_px"] > best["val_flow_px"] * 1.10:
        flag = (f"flow regressing: {cur['val_flow_px']:.2f} px now vs best "
                f"{best['val_flow_px']:.2f} px at step {best['step']:,}.")
    return {
        "best": best["val_flow_px"], "best_step": best["step"],
        "cur": cur["val_flow_px"], "flag": flag,
        "text": (f"best {best['val_flow_px']:.2f} px at step {best['step']:,}; "
                 f"now {cur['val_flow_px']:.2f} px "
                 f"(perfect 0.30, unsupervised baseline 13.43)"),
    }


def spread_health(val):
    """Does error still rise with head yaw, and is the gap widening?

    The whole point of the 3D supervision is to flatten this. A spread that
    grows over training means the model is re-specialising on frontal poses.
    """
    rows = [r for r in val if "val_l1_0_17" in r and "val_l1_30_90" in r]
    if not rows:
        return {"text": "no per-band validation", "flag": None}

    def sp(r):
        a, c = r["val_l1_0_17"], r["val_l1_30_90"]
        return 100.0 * (c - a) / a if a else 0.0

    spreads = [sp(r) for r in rows]
    cur = spreads[-1]
    k = max(1, len(spreads) // 3)
    early, late = sum(spreads[:k]) / k, sum(spreads[-k:]) / k
    flag = None
    if late > early + 8.0:
        flag = (f"SPREAD WIDENING: {early:.0f}% early to {late:.0f}% late. The "
                f"model is drifting back toward frontal poses.")
    return {
        "cur": cur, "early": early, "late": late, "flag": flag,
        "text": (f"yaw spread now {cur:.0f}% "
                 f"(mean {early:.0f}% early, {late:.0f}% late)"),
    }


def gan_health(cfg, train):
    """Is the adversarial term actually training?

    `hinge_d_loss` returns ~2.0 per term for a discriminator that cannot tell
    real from fake. A loss parked near that ceiling means the generator is
    getting no sharpening gradient, whatever the weight says.
    """
    terms = (1 if (cfg.get("w_gan") or 0) > 0 else 0) + \
            (1 if (cfg.get("w_gan_region") or 0) > 0 else 0)
    if not terms:
        return {"text": "no GAN in this run", "flag": None}
    rows = [r for r in train if "d" in r]
    if not rows:
        return {"text": "GAN configured but no discriminator loss logged",
                "flag": None}
    ceiling = IGNORANCE_PER_TERM * terms
    first, last = rows[0], rows[-1]
    rec = 100.0 * (ceiling - last["d"]) / ceiling
    rec0 = 100.0 * (ceiling - first["d"]) / ceiling
    flag = None
    if last["step"] >= 5000 and rec < 15.0:
        flag = (f"GAN INERT: d={last['d']:.3f} against {ceiling:.1f} for a "
                f"discriminator that cannot discriminate at all -- only "
                f"{rec:.0f}% of the way from ignorance after {last['step']:,} "
                f"steps. The adversarial term is not sharpening anything. "
                f"Raise lr_d, loosen the gradient clip, or widen the "
                f"discriminator; more steps will not help.")
    return {
        "d": last["d"], "ceiling": ceiling, "recovered": rec,
        "recovered0": rec0, "flag": flag,
        "text": (f"d {last['d']:.3f} of {ceiling:.1f} ignorance "
                 f"({rec:.0f}% recovered, was {rec0:.0f}% at step "
                 f"{first['step']:,})"),
    }


def throughput_health(train):
    """Flag a large slowdown, which on this box means someone else's job."""
    rows = [r for r in train if r.get("ips")]
    if len(rows) < 10:
        return {"text": "too few samples", "flag": None}
    k = max(1, len(rows) // 5)
    early = sum(r["ips"] for r in rows[:k]) / k
    late = sum(r["ips"] for r in rows[-k:]) / k
    flag = None
    if late < 0.7 * early:
        flag = (f"SLOWED: {early:.1f} to {late:.1f} img/s. Likely GPU "
                f"contention -- report it, do not resolve it.")
    return {"early": early, "late": late, "flag": flag,
            "text": f"{late:.1f} img/s now, {early:.1f} early"}


# ---------------------------------------------------------------- verdict


def split_eval(path):
    """Collapse eval3d bands into inside/outside HDTF's yaw range.

    HDTF's held-out clips span roughly +-17 deg, so that is the split point
    every comparison in this project uses. Bands are weighted by frame count.
    """
    d = json.load(open(path))
    bands = d["bands"]
    keys = [k for k in bands[0] if k not in ("lo", "hi", "n")]
    out = {"checkpoint": d.get("checkpoint"), "bands": bands}
    for side, pick in (("inside", lambda b: b["hi"] <= 17),
                       ("outside", lambda b: b["lo"] >= 17)):
        sel = [b for b in bands if pick(b)]
        n = sum(b["n"] for b in sel) or 1
        out[side] = {k: sum(b[k] * b["n"] for b in sel) / n for k in keys}
        out[side + "_n"] = n
    return out


def verdict(new_path, base_path, label_new="this run", label_base="baseline"):
    """State plainly whether the change helped, hurt, or is not shown."""
    a, b = split_eval(base_path), split_eval(new_path)
    lines = [f"Comparing **{label_new}** against **{label_base}**.", "",
             "| metric | " + label_base + " | " + label_new + " | change |",
             "|---|---|---|---|"]
    calls = []
    # hfcorr is the one metric where higher is better, so its sign is flipped.
    metrics = (("dists", NOISE_DISTS, -1), ("lpips", NOISE_LPIPS, -1),
               ("hfcorr", NOISE_HFCORR, +1))
    for side in ("inside", "outside"):
        for key, noise, good in metrics:
            if key not in a[side] or key not in b[side]:
                continue
            x, y = a[side][key], b[side][key]
            d = y - x
            if abs(d) < noise:
                call, word = "noise", "within noise"
            elif d * good > 0:
                call, word = "better", f"{abs(100*d/x):.1f}% better"
            else:
                call, word = "worse", f"{abs(100*d/x):.1f}% worse"
            calls.append(call)
            lines.append(f"| {key.upper()} {side} 17 deg | {x:.4f} | {y:.4f} "
                         f"| {d:+.4f} ({word}) |")
    # pose sensitivity: the number the 3D supervision exists to move
    for name, src in ((label_base, a), (label_new, b)):
        src["_sens"] = 100.0 * (src["outside"]["dists"] - src["inside"]["dists"]) \
            / src["inside"]["dists"]
    lines += ["", f"Pose sensitivity (DISTS inside to outside): "
                  f"{a['_sens']:+.1f}% for {label_base}, "
                  f"{b['_sens']:+.1f}% for {label_new}."]

    better, worse = calls.count("better"), calls.count("worse")
    if better and not worse:
        head = "VERDICT: improved."
    elif worse and not better:
        head = "VERDICT: regressed."
    elif better and worse:
        head = "VERDICT: mixed -- better on some metrics, worse on others."
    else:
        head = ("VERDICT: no difference shown. Every metric moved less than "
                "the noise threshold, so the change is not demonstrated "
                "either way.")
    lines = [head, ""] + lines
    lines += ["", f"Thresholds: DISTS {NOISE_DISTS}, LPIPS {NOISE_LPIPS}, "
                  f"HFCORR {NOISE_HFCORR}. These "
                  "are stated assumptions, not a measured repeat-run variance; "
                  "no configuration here has been trained twice."]
    return "\n".join(lines)


def run_eval(run, cfg, device, out_json):
    """Score best.pt with eval3d.py. Falls back to last.pt."""
    ck = os.path.join(run, "best.pt")
    if not os.path.exists(ck):
        ck = os.path.join(run, "last.pt")
    if not os.path.exists(ck):
        return None, "no checkpoint to score"
    cmd = [sys.executable, "-I", os.path.join(HERE, "tools", "eval3d.py"),
           "--checkpoint", ck,
           "--data", cfg.get("data", "/mnt/pasindu_drive/gaga_data"),
           "--split", cfg.get("val_split", "holdout"),
           "--size", str(cfg.get("size", 256)),
           "--ref-size", str(cfg.get("ref_size", 256)),
           # batch 4, not 8: an eval at 8 has been OOM-killed on this box when
           # another user holds most of a card.
           "--batch", "4",
           "--device", "cuda:0",
           "--json-out", out_json]
    env = dict(os.environ)
    # eval3d takes cuda:0 of whatever is visible; mask rather than index, so a
    # busy card can be avoided without touching anyone else's job.
    env.setdefault("CUDA_VISIBLE_DEVICES", device)
    p = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        tail = (p.stderr or p.stdout or "").strip().splitlines()[-4:]
        return None, "eval failed: " + " / ".join(tail)
    return out_json, None


# ---------------------------------------------------------------- report


def build(run, cfg, baseline, label_base, eval_json):
    train, val = read_rows(run)
    running = alive(run)
    pr = progress(cfg, train, running)
    vh = val_health(val)
    fh = flow_health(val)
    sh = spread_health(val)
    gh = gan_health(cfg, train)
    th = throughput_health(train)

    name = os.path.basename(run.rstrip("/"))
    L = [f"# {name}", "",
         f"_{time.strftime('%Y-%m-%d %H:%M')}_  |  "
         f"**{'running' if running else 'not running'}**", ""]

    knobs = {k: cfg[k] for k in ("preset", "size", "batch", "lr", "lr_d",
                                 "w_gan", "w_gan_region", "w_l1", "w_vgg",
                                 "w_region", "w_flow", "w_flow_end", "flow_hold",
                                 "flow_refine") if k in cfg}
    L += ["## Configuration", "",
          "  ".join(f"`{k}={v}`" for k, v in knobs.items()), ""]

    L += ["## Progress", "", pr["text"], "",
          "## Checks", "",
          f"- validation: {vh['text']}",
          f"- flow: {fh['text']}",
          f"- pose: {sh['text']}",
          f"- adversarial: {gh['text']}",
          f"- throughput: {th['text']}", ""]

    flags = [x["flag"] for x in (vh, fh, sh, gh, th) if x.get("flag")]
    if flags:
        L += ["## Needs attention", ""] + [f"- {f}" for f in flags] + [""]
    else:
        L += ["## Needs attention", "", "- nothing flagged.", ""]

    frows = [r for r in val if "val_flow_px" in r]
    if frows:
        L += ["## Flow error by yaw band (px; perfect 0.30)", "",
              "| step | overall | 0-17 | 17-30 | 30-90 |",
              "|---|---|---|---|---|"]
        for r in frows[-12:]:
            def g(k):
                v = r.get(k)
                return f"{v:.2f}" if v is not None else "-"
            L.append(f"| {r['step']:,} | {g('val_flow_px')} | "
                     f"{g('val_flowpx_0_17')} | {g('val_flowpx_17_30')} | "
                     f"{g('val_flowpx_30_90')} |")
        L += [""]

    if val and cfg.get("training_data") == "HDTF":
        L += ["## Validation on real lip crops", "",
              "| Step | Mouth RGB | Frame-to-frame RGB difference |",
              "|---|---|---|"]
        for row in val[-12:]:
            L.append(f"| {row['step']:,} | {row['val_mouth_rgb']:.5f} | "
                     f"{row['val_mouth_delta']:.5f} |")
        L.append("")
    elif val:
        L += ["## Validation by yaw band", "",
              "| step | overall | 0-17 | 17-30 | 30-90 | spread |",
              "|---|---|---|---|---|---|"]
        for r in val[-12:]:
            a = r.get("val_l1_0_17"); c = r.get("val_l1_30_90")
            s = f"{100*(c-a)/a:.0f}%" if (a and c) else "-"
            mark = "  <- best" if r["step"] == vh.get("best_step") else ""
            L.append(f"| {r['step']:,} | {r['val_l1']:.4f} | "
                     f"{r.get('val_l1_0_17', float('nan')):.4f} | "
                     f"{r.get('val_l1_17_30', float('nan')):.4f} | "
                     f"{r.get('val_l1_30_90', float('nan')):.4f} | {s}{mark} |")
        L.append("")

    if eval_json and os.path.exists(eval_json):
        L += ["## Scored", ""]
        if baseline and os.path.exists(baseline):
            L += [verdict(eval_json, baseline, name, label_base), ""]
        else:
            e = split_eval(eval_json)
            L += [f"DISTS inside 17 deg {e['inside']['dists']:.4f}, "
                  f"outside {e['outside']['dists']:.4f}. "
                  f"No baseline given, so no verdict.", ""]
        L += [f"Full numbers: `{eval_json}`", ""]

    L += ["---", "",
          "Written by `tools/watch_run.py`. Every figure above is a plain read "
          "of `log.jsonl` and the eval JSON; nothing is inferred.", ""]
    return "\n".join(L), running, flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="a training output directory")
    ap.add_argument("--baseline", default=None,
                    help="an eval3d JSON to compare against")
    ap.add_argument("--baseline-label", default="baseline")
    ap.add_argument("--follow", action="store_true",
                    help="keep watching until the run ends")
    ap.add_argument("--every", type=int, default=600,
                    help="seconds between checks in --follow")
    ap.add_argument("--eval-on-finish", action="store_true",
                    help="score best.pt with eval3d.py when the run ends")
    ap.add_argument("--eval-now", action="store_true",
                    help="score best.pt immediately, without waiting")
    ap.add_argument("--eval-device", default="0",
                    help="value for CUDA_VISIBLE_DEVICES during the eval")
    ap.add_argument("--eval-json", default=None)
    ap.add_argument("--quiet", action="store_true",
                    help="write STATUS.md but print nothing")
    args = ap.parse_args()

    run = os.path.abspath(args.run)
    if not os.path.isdir(run):
        sys.exit(f"no such run directory: {run}")
    cfg = read_config(run)
    status_path = os.path.join(run, "STATUS.md")
    eval_json = args.eval_json or os.path.join(run, "eval_best.json")

    scored = eval_json if os.path.exists(eval_json) else None

    def emit(scored_path):
        text, running, flags = build(run, cfg, args.baseline,
                                     args.baseline_label, scored_path)
        with open(status_path, "w") as fh:
            fh.write(text)
        if not args.quiet:
            print(text)
        return running, flags

    if args.eval_now:
        scored, err = run_eval(run, cfg, args.eval_device, eval_json)
        if err and not args.quiet:
            print(f"[watch] {err}", file=sys.stderr)

    running, _ = emit(scored)

    if not args.follow:
        if args.eval_on_finish and not running and not scored:
            scored, err = run_eval(run, cfg, args.eval_device, eval_json)
            if err and not args.quiet:
                print(f"[watch] {err}", file=sys.stderr)
            emit(scored)
        return

    while running:
        time.sleep(max(30, args.every))
        running, _ = emit(scored)

    if args.eval_on_finish and not scored:
        scored, err = run_eval(run, cfg, args.eval_device, eval_json)
        if err and not args.quiet:
            print(f"[watch] {err}", file=sys.stderr)
    emit(scored)
    if not args.quiet:
        print(f"\n[watch] run ended; status at {status_path}")


if __name__ == "__main__":
    main()
