# coding: utf-8
"""DISTS (Ding et al., 2020), vendored unchanged but for the weights path.

Why vendored rather than a dependency: it is 48 KB and MIT licensed, the learned
alpha/beta weights ship with it, and the alternative was installing into lite-venv
while a training run is live in that venv.

Why DISTS at all: on GFVC-compressed face video -- which is exactly what this project
produces -- DISTS correlates 0.86 (PLCC) with human mean opinion scores, against 0.52
for PSNR and 0.53 for SSIM (Chen et al., "Generative Models at the Frontier of
Compression: A Survey on Generative Face Video Coding", 2025, Table 5). The metrics
this project reported first were the two weakest ones in that table.

Upstream: https://github.com/dingkeyan93/DISTS
"""

from .dists_pt import DISTS

__all__ = ["DISTS"]
