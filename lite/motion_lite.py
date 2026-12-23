# coding: utf-8
"""LiteMotion: a small student for LivePortrait's motion extractor (M).

Why this exists
---------------
M is 28.1 M parameters and, measured through the live demo, **41% of an endpoint's frame
time** -- the single largest cost in the pipeline and the only part never attacked. The
renderer this project is named after is 17%. See `ARCHITECTURE_V2.md` sections 2 and 3.1.

The output contract is not ours to choose
-----------------------------------------
LivePortrait's receiver and this project's codec both consume M's exact output dictionary,
so LiteMotion reproduces it key for key, including the **66-bin pose classification heads**
rather than regressing degrees directly. That is deliberate:

* `Teacher.kp_info`, `lite/compose.py`, `webapp/server.py` and `motion_codec.py` all call
  `headpose_pred_to_degree` on these logits. Emitting degrees instead would mean editing
  every one of them, and a v2 sender could no longer talk to a v1 receiver.
* Distillation gets a better signal from 66 logits than from one scalar: the teacher's
  distribution carries its uncertainty, and KL against it is a far richer target than L1
  against its argmax. A pose the teacher is unsure about should not be learned as a
  confident answer.

Design, and why it is not a MobileNet
-------------------------------------
The obvious move is depthwise-separable convolutions -- fewer FLOPs, and it is what JVET's
own GFVC lightweighting contributions use. It is probably the wrong move *here*, and the
reason is measured: this pipeline is **launch-bound, not FLOP-bound**. `DenseMotion25D`
costs 3.63 ms at 3.5x *fewer* FLOPs than the generator's 2.03 ms, purely because it is many
small layers. A separable convolution replaces one kernel launch with two plus an extra
round trip to memory. On a 112 GB/s laptop GPU that can lose in wall-clock while winning on
paper.

So: **standard 3x3 convolutions, few stages, no attention, no LayerNorm.** BatchNorm rather
than GroupNorm or LayerNorm, for two concrete reasons -- it folds into the preceding
convolution at inference (free latency), and its per-channel gamma is the signal the
gamma-based channel pruning in `UPGRADE_PLAN.md` 6.3 needs.

Measured (Quadro RTX 6000, fp16, batch 1, 256 px, median of 100)
----------------------------------------------------------------
=================  ========  ========  ============  ========
model              params    ms        ms (graph)    vs M
=================  ========  ========  ============  ========
LivePortrait M     28.12 M   7.07      5.92          1.00x
tiny                1.56 M   0.44      0.45          **16.1x**
small               2.47 M   0.49      0.51          14.3x
**wide**            3.08 M   **0.46**  0.47          **15.2x**
=================  ========  ========  ============  ========

The launch-bound bet paid off, and the result is better than a speedup.

**All three presets land within 11% of each other, while differing 2x in parameters.** Depth
costs time here; width is nearly free. `wide` has the *most* capacity (3.08 M) and is
*faster* than `small` (2.47 M), purely because it has fewer stages to launch.

So the choice is not a speed/quality trade at all -- **take `wide`, because the capacity is
free.** Revisit only on the RTX 2050: at 1/6 the memory bandwidth, width is no longer free
and the ranking can invert. That is what `tools/bench_motion.py` is for.

Also note graph capture helps the *teacher* (7.07 -> 5.92 ms, 16%) and does nothing for
LiteMotion (0.44 -> 0.45 ms). There are too few launches left to hide.

One caveat on the comparison: 7.07 ms is M's forward pass alone. The 12.4 ms "motion
extract" stage in `ARCHITECTURE_V2.md` section 2 is the whole step as the live demo measures
it -- resize, upload, forward, and the keypoint post-processing. Do not subtract one from
the other.
"""
from __future__ import annotations

import torch
from torch import nn

NUM_KP = 21
NUM_BINS = 66          # fixed by headpose_pred_to_degree; do not change


class ConvBNAct(nn.Sequential):
    """conv -> BN -> ReLU, the whole vocabulary of this network.

    ReLU, not GELU or SiLU: on a bandwidth-bound laptop GPU the activation is a memory pass,
    and ReLU is the one every inference backend fuses into the convolution.
    """

    def __init__(self, cin, cout, k=3, s=1):
        super().__init__(
            nn.Conv2d(cin, cout, k, s, padding=k // 2, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


class ResBlock(nn.Module):
    """Two 3x3 convolutions with a residual. One block, two launches."""

    def __init__(self, dim):
        super().__init__()
        self.c1 = ConvBNAct(dim, dim)
        self.c2 = nn.Conv2d(dim, dim, 3, 1, 1, bias=False)
        self.n2 = nn.BatchNorm2d(dim)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.n2(self.c2(self.c1(x))))


class LiteMotion(nn.Module):
    """(B,3,256,256) in [0,1] -> the same dictionary LivePortrait's M returns.

    Keys, shapes and meanings, all fixed by the existing receiver:

    ======== ============== ====================================================
    key      shape          meaning
    ======== ============== ====================================================
    kp       (B, 63)        canonical implicit keypoints, 21 x 3, flattened
    exp      (B, 63)        expression deltas, 21 x 3, flattened -- the payload
    pitch    (B, 66)        pose logits, degrees via headpose_pred_to_degree
    yaw      (B, 66)        "
    roll     (B, 66)        "
    t        (B, 3)         translation
    scale    (B, 1)         scale
    ======== ============== ====================================================

    The caller reshapes; this module does not, so it is a drop-in for
    `MotionExtractor.forward`.
    """

    presets = {
        # name:      (stem, dims,                 depths)
        "tiny":      (24, (24, 48, 96, 160),  (1, 1, 2, 2)),
        "small":     (32, (32, 64, 128, 192), (1, 2, 2, 2)),
        "wide":      (48, (48, 96, 160, 224), (1, 1, 1, 2)),   # fewer, wider: launch-bound bet
        # 11 Dec: `wide` (3.08 M) lands +0.0060 DISTS behind M -- 88% of the student's whole
        # margin over LivePortrait -- and a corrected objective did not move it, so the gap
        # is capacity, not supervision. Since all of tiny/small/wide came within 11% of each
        # other on latency (the stage is launch-bound, not FLOP-bound), capacity here may be
        # nearly free. These exist to find the largest model that still fits the budget.
        "xl":        (64, (64, 128, 256, 384), (1, 1, 2, 2)),
        "xxl":       (96, (96, 192, 384, 512), (1, 1, 2, 3)),
    }

    def __init__(self, preset="small", stem=None, dims=None, depths=None, num_kp=NUM_KP):
        super().__init__()
        if preset is not None:
            p_stem, p_dims, p_depths = self.presets[preset]
            stem = p_stem if stem is None else stem
            dims = p_dims if dims is None else dims
            depths = p_depths if depths is None else depths
        assert len(dims) == len(depths), "one depth per stage"
        self.num_kp = num_kp

        # stride-4 stem: 256 -> 64 in one launch. The teacher does the same, and most of the
        # cost of any image network is the layers that still run at full resolution.
        layers = [ConvBNAct(3, stem, k=4, s=4), ConvBNAct(stem, dims[0])]
        for i, (d, n) in enumerate(zip(dims, depths)):
            if i > 0:
                layers.append(ConvBNAct(dims[i - 1], d, k=3, s=2))
            layers += [ResBlock(d) for _ in range(n)]
        self.trunk = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)

        f = dims[-1]
        self.fc_kp = nn.Linear(f, 3 * num_kp)
        self.fc_exp = nn.Linear(f, 3 * num_kp)
        self.fc_t = nn.Linear(f, 3)
        self.fc_scale = nn.Linear(f, 1)
        self.fc_pitch = nn.Linear(f, NUM_BINS)
        self.fc_yaw = nn.Linear(f, NUM_BINS)
        self.fc_roll = nn.Linear(f, NUM_BINS)

        self.apply(self._init)
        # scale starts at 1.0, not 0.0. The warp divides by it, so a scale near zero in the
        # first steps produces enormous keypoints and the loss goes to NaN before the model
        # has learned anything.
        nn.init.zeros_(self.fc_scale.weight)
        nn.init.ones_(self.fc_scale.bias)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        f = self.pool(self.trunk(x)).flatten(1)
        return {
            "kp": self.fc_kp(f),
            "exp": self.fc_exp(f),
            "t": self.fc_t(f),
            "scale": self.fc_scale(f),
            "pitch": self.fc_pitch(f),
            "yaw": self.fc_yaw(f),
            "roll": self.fc_roll(f),
        }

    def num_params(self):
        return sum(p.numel() for p in self.parameters())
