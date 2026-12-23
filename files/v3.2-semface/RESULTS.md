# SemFace sender comparison

Mouth aperture and velocity errors use the aligned source crop. Lag is in source frames. The blur repeat is excluded from the means.

| Clip | Model | Drive | Low-yaw PSNR | Lip correlation | Amplitude ratio | Aperture MAE | Velocity MAE | Lag | Blink F1 image-left/right |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| my_video | v28 | v3d | 18.908 | 0.859 | 0.779 | 0.016 | 0.004 | 0.000 | 0.00/0.52 |
| my_video | v28 | v3c_raw | 18.886 | 0.843 | 0.806 | 0.017 | 0.004 | 0.000 | 0.00/0.17 |
| my_video | v28 | v3c_cal | 18.868 | 0.838 | 0.831 | 0.017 | 0.004 | 0.000 | 0.00/0.13 |
| my_video | v28 | v3c_lips | 18.893 | 0.884 | 0.985 | 0.015 | 0.004 | 0.000 | 0.00/0.24 |
| my_video | blink | v3d | 18.896 | 0.880 | 0.852 | 0.014 | 0.004 | 0.000 | 0.00/0.57 |
| my_video | blink | v3c_raw | 18.879 | 0.817 | 0.853 | 0.018 | 0.004 | 0.000 | 0.00/0.59 |
| my_video | blink | v3c_cal | 18.858 | 0.867 | 0.938 | 0.017 | 0.004 | 0.000 | 0.00/0.43 |
| my_video | blink | v3c_lips | 18.877 | 0.878 | 0.971 | 0.017 | 0.004 | 0.000 | 0.00/0.52 |
| matric_comparison | v28 | v3d | 22.385 | 0.853 | 0.767 | 0.016 | 0.004 | 2.000 | 0.30/0.46 |
| matric_comparison | v28 | v3c_raw | 22.368 | 0.847 | 0.805 | 0.017 | 0.004 | 2.000 | 0.30/0.55 |
| matric_comparison | v28 | v3c_cal | 22.352 | 0.860 | 0.778 | 0.017 | 0.004 | 2.000 | 0.28/0.38 |
| matric_comparison | v28 | v3c_lips | 22.429 | 0.855 | 0.733 | 0.018 | 0.004 | 2.000 | 0.28/0.48 |
| matric_comparison | blink | v3d | 22.281 | 0.853 | 0.797 | 0.016 | 0.004 | 2.000 | 0.29/0.77 |
| matric_comparison | blink | v3c_raw | 22.265 | 0.854 | 0.808 | 0.016 | 0.004 | 2.000 | 0.42/0.83 |
| matric_comparison | blink | v3c_cal | 22.221 | 0.858 | 0.793 | 0.017 | 0.004 | 2.000 | 0.27/0.60 |
| matric_comparison | blink | v3c_lips | 22.290 | 0.860 | 0.727 | 0.018 | 0.004 | 2.000 | 0.41/0.86 |
| JonKyl_0 | v28 | v3d | 17.775 | 0.867 | 0.785 | 0.064 | 0.018 | 0.000 | 0.50/0.74 |
| JonKyl_0 | v28 | v3c_raw | 17.772 | 0.874 | 0.796 | 0.054 | 0.017 | 0.000 | 0.53/0.74 |
| JonKyl_0 | v28 | v3c_cal | 17.772 | 0.804 | 0.667 | 0.092 | 0.019 | 0.000 | 0.00/0.00 |
| JonKyl_0 | v28 | v3c_lips | 17.805 | 0.794 | 0.685 | 0.099 | 0.019 | 0.000 | 0.25/0.22 |
| JonKyl_0 | blink | v3d | 17.846 | 0.863 | 0.830 | 0.061 | 0.018 | 0.000 | 0.59/0.70 |
| JonKyl_0 | blink | v3c_raw | 17.843 | 0.876 | 0.834 | 0.050 | 0.017 | 0.000 | 0.59/0.70 |
| JonKyl_0 | blink | v3c_cal | 17.845 | 0.809 | 0.699 | 0.089 | 0.018 | 0.000 | 0.00/0.40 |
| JonKyl_0 | blink | v3c_lips | 17.880 | 0.798 | 0.709 | 0.097 | 0.019 | 0.000 | 0.00/0.62 |
| JimRisch_0 | v28 | v3d | 21.577 | 0.835 | 0.777 | 0.030 | 0.012 | 2.000 | 0.18/0.63 |
| JimRisch_0 | v28 | v3c_raw | 21.538 | 0.759 | 0.806 | 0.037 | 0.013 | 2.000 | 0.18/0.61 |
| JimRisch_0 | v28 | v3c_cal | 21.432 | 0.762 | 0.765 | 0.048 | 0.013 | 2.000 | 0.19/0.55 |
| JimRisch_0 | v28 | v3c_lips | 21.421 | 0.806 | 0.898 | 0.049 | 0.012 | 2.000 | 0.18/0.62 |
| JimRisch_0 | blink | v3d | 21.638 | 0.843 | 0.832 | 0.028 | 0.012 | 2.000 | 0.32/0.66 |
| JimRisch_0 | blink | v3c_raw | 21.607 | 0.779 | 0.827 | 0.034 | 0.013 | 2.000 | 0.25/0.61 |
| JimRisch_0 | blink | v3c_cal | 21.494 | 0.755 | 0.786 | 0.045 | 0.013 | 2.000 | 0.26/0.57 |
| JimRisch_0 | blink | v3c_lips | 21.483 | 0.793 | 0.926 | 0.049 | 0.012 | 2.000 | 0.33/0.61 |
| JimRisch_0_blur | v28 | v3d | 21.625 | 0.801 | 0.766 | 0.031 | 0.013 | 2.000 | 0.26/0.63 |
| JimRisch_0_blur | v28 | v3c_raw | 21.577 | 0.750 | 0.778 | 0.037 | 0.013 | 2.000 | 0.18/0.58 |
| JimRisch_0_blur | v28 | v3c_cal | 21.470 | 0.764 | 0.750 | 0.049 | 0.013 | 2.000 | 0.19/0.59 |
| JimRisch_0_blur | v28 | v3c_lips | 21.454 | 0.778 | 0.901 | 0.053 | 0.013 | 2.000 | 0.18/0.64 |
| JimRisch_0_blur | blink | v3d | 21.675 | 0.824 | 0.817 | 0.028 | 0.012 | 2.000 | 0.25/0.66 |
| JimRisch_0_blur | blink | v3c_raw | 21.634 | 0.761 | 0.806 | 0.036 | 0.013 | 2.000 | 0.44/0.57 |
| JimRisch_0_blur | blink | v3c_cal | 21.525 | 0.753 | 0.755 | 0.046 | 0.013 | 2.000 | 0.25/0.57 |
| JimRisch_0_blur | blink | v3c_lips | 21.508 | 0.776 | 0.926 | 0.053 | 0.013 | 2.000 | 0.52/0.67 |

## Mean paired change on four clean clips

| Model | Change | Lip correlation | Aperture MAE | Velocity MAE |
|---|---|---:|---:|---:|
| v28 | v3d to v3c_raw | -0.0225 | -0.0005 | +0.0001 |
| v28 | v3c_raw to v3c_cal | -0.0146 | +0.0123 | +0.0003 |
| v28 | v3c_cal to v3c_lips | +0.0185 | +0.0020 | -0.0002 |
| blink | v3d to v3c_raw | -0.0286 | -0.0002 | -0.0001 |
| blink | v3c_raw to v3c_cal | -0.0091 | +0.0124 | +0.0004 |
| blink | v3c_cal to v3c_lips | +0.0102 | +0.0034 | -0.0002 |

## Image-left eye on my_video

| Stage | Aperture correlation | Amplitude ratio |
|---|---:|---:|
| source_tracker | 0.990 | 1.108 |
| flame | 0.979 | 0.753 |
| flame_v3c_cal | 0.961 | 0.806 |
| flame_v3c_lips | 0.961 | 0.815 |
| v28-v3d | 0.830 | 0.203 |
| blink-v3d | 0.852 | 0.275 |
| blink-v3c_lips | 0.779 | 0.265 |

FLAME and MediaPipe use different aperture landmarks.

## CPU lip correction time

| Clip | Frames corrected | Median ms | P95 ms |
|---|---:|---:|---:|
| my_video | 321 | 0.043 | 0.079 |
| matric_comparison | 468 | 0.039 | 0.044 |
| JonKyl_0 | 300 | 0.067 | 0.110 |
| JimRisch_0 | 300 | 0.040 | 0.067 |
| JimRisch_0_blur | 300 | 0.076 | 0.119 |

See the [matched CUDA benchmark](logs/benchmark.log) and the [earlier cross-check](logs/benchmark-check.log). Both exceeded 2×; use the lower measured speedup, 3.03×, because GAGAvatar's time varied.
