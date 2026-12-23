# v3.5 evaluation

Equal means across four clean clips. Worst PSNR includes the blurred repeat.

| Model | Aperture MAE | Correlation | Closing MAE | Left F1 | Right F1 | Worst low-yaw PSNR change | Speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| v28 | 0.03323 | 0.8641 | 0.0205 | 0.484 | 0.699 | +0.000 dB | 2.99× |
| branches | 0.03205 | 0.8702 | 0.0203 | 0.489 | 0.693 | -0.177 dB | 3.46× |
| control | 0.03221 | 0.8683 | 0.0208 | 0.499 | 0.717 | -0.180 dB | 4.17× |
| mouth | 0.03215 | 0.8707 | 0.0206 | 0.498 | 0.705 | -0.178 dB | 4.24× |
| geometry | 0.03491 | 0.8607 | 0.0197 | 0.488 | 0.743 | -0.211 dB | 4.27× |

Expanded-data candidate none.

## Same-checkpoint branch ablation

| Clip | Off | Mouth only | Eyes only | All |
|---|---:|---:|---:|---:|
| my_video2 | 0.01990 | 0.01967 | 0.01984 | 0.01961 |
| matric_comparison | 0.01636 | 0.01645 | 0.01647 | 0.01651 |
| JonKyl_0 | 0.06495 | 0.06452 | 0.06489 | 0.06464 |
| JimRisch_0 | 0.02740 | 0.02743 | 0.02760 | 0.02744 |
| JimRisch_0_blur | 0.02923 | 0.02862 | 0.02907 | 0.02847 |

## Intermediate checkpoints and regional error

`check_intermediate.sh` renders the saved v3.5 control checkpoints from
steps 1,750 and 2,500 on `my_video2.mp4`, where the 3,000-step checkpoint
exceeded the 0.10 dB low-yaw PSNR budget. It uses the cached drive, aligned
targets, v2.8 render and 3,000-step render. The original personal clip
was excluded. All scored renders are 512×512.

The regional comparison uses target landmarks to position padded boxes
around the lips and each eye. It partitions the existing soft face mask
by those boxes and their complement. Each region's contribution is its
masked sum of squared RGB error divided by the full face-mask weight,
then averaged across usable frames with target landmarks and absolute
yaw below 5°. The region deltas add up to the change in mean masked MSE
on those frames. The complement includes the rest of the face and any
soft mask boundary over adjacent pixels.

### Saved checkpoint screen on my_video2

| v3.5 control checkpoint | Aperture MAE | Change vs v2.8 | Lip correlation | Blink F1 left / right | 0–5° PSNR | PSNR change |
|---|---:|---:|---:|---:|---:|---:|
| v2.8 baseline | 0.02250 | 0.0% | 0.9020 | 0.951 / 0.970 | 23.672 | 0.000 dB |
| Step 1,750 (`best.pt`) | 0.02357 | +4.7% | 0.9049 | 0.955 / 0.966 | 23.592 | −0.080 dB |
| Step 2,500 (`best_real.pt`) | 0.02627 | +16.7% | 0.8877 | 0.965 / 0.966 | 23.618 | −0.054 dB |
| Step 3,000 (`last.pt`) | 0.01912 | −15.0% | 0.9211 | 0.969 / 0.966 | 23.492 | −0.180 dB |

Both intermediate checkpoints met the PSNR budget on this clip and increased
aperture error. The final checkpoint improved aperture error and exceeded the
PSNR budget. This screen used the known failure clip for both checkpoint
comparisons. Cross-clip scoring of those two checkpoints was skipped after both
failed the combined motion and PSNR screen. The two renders used CUDA graph
replay on GPU 0. These exports did not include a paired GAGAvatar speed test.

### Regional error change at step 3,000 versus v2.8

| Clip | Frames | Mouth | Left eye | Right eye | Remaining mask | Mean 0–5° PSNR change |
|---|---:|---:|---:|---:|---:|---:|
| my_video2 | 338 | −0.215 | +0.153 | +0.025 | +10.143 | −0.180 dB |
| matric_comparison | 392 | +0.201 | −0.014 | +0.099 | +5.649 | −0.069 dB |
| JonKyl_0 | 85 | −0.232 | −0.179 | −0.303 | −38.008 | +0.166 dB |
| JimRisch_0 | 150 | +0.804 | +0.043 | −0.214 | −26.882 | +0.251 dB |

Positive values indicate added squared error on the 8-bit RGB scale.
On my_video2 the remaining mask covers 89.1% of the mask weight and
contributed +10.143 to a net +10.107 MSE increase. Mouth and eye changes
combined contributed −0.037. The same broad region accounts for most of the
changes on the other clips, with the direction varying by clip. The
measurement locates the error and cannot identify whether the warp,
texture reconstruction or silhouette alignment caused it. The results
support testing a localized correction with v2.8 frozen if a new
training experiment is planned.
