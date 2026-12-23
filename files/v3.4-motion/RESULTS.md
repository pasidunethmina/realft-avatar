# v3.4 renderer comparison

Motion scores average four clean clips. Worst low-yaw PSNR includes the blurred repeat.
Speed measures 512 px CUDA rendering.

| Arm | Mouth correlation | Aperture MAE | Image-left blink F1 | Image-right blink F1 | Worst PSNR vs v2.8 | Speed vs GAGAvatar |
|---|---:|---:|---:|---:|---:|---:|
| v28 | 0.864 | 0.0332 | 0.484 | 0.699 | +0.000 dB | 2.90× |
| control | 0.860 | 0.0346 | 0.496 | 0.679 | -0.058 dB | 2.90× |
| highres | 0.860 | 0.0346 | 0.501 | 0.709 | -0.058 dB | 2.87× |
| gate | 0.856 | 0.0352 | 0.496 | 0.705 | -0.059 dB | 2.88× |
| branches | 0.870 | 0.0321 | 0.489 | 0.693 | -0.177 dB | 2.70× |

Combination candidates require a measurable motion gain and pass both guardrails.
Qualifying flags none.
