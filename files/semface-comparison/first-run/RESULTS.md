# Lightweight versus SemFace

Both receivers replayed the same saved driving motion and reference frame. Lower DISTS, LPIPS and aperture MAE are better. Higher PSNR and blink F1 are better.

| Clip | Receiver | DISTS | LPIPS | 0–5° PSNR | Mouth MAE | Closing MAE | Blink F1 L/R |
|---|---|---:|---:|---:|---:|---:|---:|
| JimRisch_0 | lightweight | 0.1309 | 0.1025 | 21.5657 | 0.0274 | 0.0209 | 0.182 / 0.640 |
| JimRisch_0 | semface | 0.1305 | 0.0996 | 19.3715 | 0.0382 | 0.0191 | 0.556 / 0.745 |
| JonKyl_0 | lightweight | 0.1245 | 0.0978 | 17.7685 | 0.0639 | 0.0292 | 0.533 / 0.737 |
| JonKyl_0 | semface | 0.1163 | 0.0895 | 17.7650 | 0.0704 | 0.0295 | 0.571 / 0.552 |
| matric_comparison | lightweight | 0.1497 | 0.1462 | 22.4018 | 0.0159 | 0.0165 | 0.301 / 0.293 |
| matric_comparison | semface | 0.1349 | 0.1249 | 22.6614 | 0.0144 | 0.0161 | 0.825 / 0.500 |
| my_video2 | lightweight | 0.1257 | 0.1034 | 23.6733 | 0.0185 | 0.0120 | 0.964 / 0.970 |
| my_video2 | semface | 0.1214 | 0.0973 | 22.5763 | 0.0098 | 0.0135 | 0.954 / 0.924 |
| Equal-clip mean | lightweight | 0.1327 | 0.1125 | 21.3523 | 0.0314 | 0.0197 | 0.495 / 0.660 |
| Equal-clip mean | semface | 0.1258 | 0.1028 | 20.5936 | 0.0332 | 0.0195 | 0.726 / 0.680 |

DISTS and LPIPS use every fifth valid aligned frame. The scores use the same real-frame soft mask for both arms.

## Matched render speed

Quadro RTX 5000, 512×512, batch one, FP16, CUDA graphs. Each clip used 20 warm-up frames per model.

| Clip | Receiver | Frames | Mean throughput (FPS) | Median FPS | Median ms | P95 ms |
|---|---|---:|---:|---:|---:|---:|
| JimRisch_0 | lightweight | 300 | 105.29 | 105.41 | 9.486 | 9.551 |
| JimRisch_0 | semface | 300 | 107.49 | 107.52 | 9.300 | 9.527 |
| JonKyl_0 | lightweight | 300 | 104.46 | 104.92 | 9.531 | 9.584 |
| JonKyl_0 | semface | 300 | 108.70 | 108.88 | 9.184 | 9.423 |
| matric_comparison | lightweight | 468 | 104.29 | 104.38 | 9.580 | 9.687 |
| matric_comparison | semface | 468 | 108.67 | 109.28 | 9.151 | 10.002 |
| my_video2 | lightweight | 453 | 102.94 | 102.95 | 9.713 | 9.835 |
| my_video2 | semface | 453 | 105.40 | 107.54 | 9.299 | 10.886 |
| All frames | lightweight | 1521 | 104.11 | 104.49 | 9.570 | 9.799 |
| All frames | semface | 1521 | 107.45 | 108.70 | 9.200 | 10.288 |

The benchmark alternates render order each frame and synchronizes CUDA before and after each render. It times prepared CPU motion inputs through GPU RGB output, including input uploads. Lightweight receives normalized keypoints and SemFace receives FLAME parameters. Tracking, input preparation, avatar setup, display download, encoding and network time are excluded. Mean throughput uses total frames divided by total measured render time. Median FPS uses 1,000 divided by median milliseconds.
