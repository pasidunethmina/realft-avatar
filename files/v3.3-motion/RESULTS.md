# v3.3 motion results

## Mean across four clean clips

Lower errors are better. Opening and closing errors measure the change in normalized lip aperture per source frame. Blink F1 uses image sides.

| Model | Lip correlation | Aperture error | Near closed | Opening | Closing | Velocity | Left F1 | Right F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v28 | 0.8534 | 0.0317 | 0.0155 | 0.0231 | 0.0200 | 0.0095 | 0.2458 | 0.5856 |
| blink | 0.8598 | 0.0297 | 0.0125 | 0.0228 | 0.0196 | 0.0096 | 0.3004 | 0.6749 |
| control | 0.8470 | 0.0322 | 0.0159 | 0.0223 | 0.0199 | 0.0095 | 0.2568 | 0.5714 |
| mouth | 0.8570 | 0.0316 | 0.0117 | 0.0230 | 0.0200 | 0.0098 | 0.2767 | 0.6589 |
| eyes | 0.8534 | 0.0314 | 0.0172 | 0.0219 | 0.0198 | 0.0095 | 0.2482 | 0.6234 |

## Guardrails

PSNR changes are relative to v2.8 below 5° absolute yaw. The worst change includes the blurred repeat. Speed uses the lowest measured median speedup across matched CUDA render runs on a shared GPU. Timing varied with load.

| Model | Speed vs GAGAvatar | Lowest PSNR change (dB) | Within both limits |
|---|---:|---:|---|
| v28 | 2.6231 | 0.0000 | yes |
| blink | 2.4501 | -0.1038 | no |
| control | 2.4677 | -0.0506 | yes |
| mouth | 2.4451 | -0.0608 | yes |
| eyes | 3.0227 | -0.1057 | no |

## my_video

Low-yaw PSNR covers 321 frames.

| Model | PSNR | Lag | Lip correlation | Aperture error | Near closed | Opening | Closing | Velocity | Left F1 | Right F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v28 | 18.9078 | 0 | 0.8592 | 0.0163 | 0.0094 | 0.0121 | 0.0112 | 0.0039 | 0.0000 | 0.5161 |
| blink | 18.8956 | 0 | 0.8802 | 0.0141 | 0.0052 | 0.0129 | 0.0106 | 0.0039 | 0.0000 | 0.5679 |
| control | 18.9963 | -1 | 0.8252 | 0.0173 | 0.0075 | 0.0133 | 0.0132 | 0.0041 | 0.0000 | 0.5373 |
| mouth | 18.8736 | 0 | 0.8694 | 0.0153 | 0.0069 | 0.0132 | 0.0107 | 0.0039 | 0.0000 | 0.5405 |
| eyes | 18.9484 | 0 | 0.8474 | 0.0173 | 0.0080 | 0.0133 | 0.0119 | 0.0039 | 0.0000 | 0.5714 |

## matric_comparison

Low-yaw PSNR covers 392 frames.

| Model | PSNR | Lag | Lip correlation | Aperture error | Near closed | Opening | Closing | Velocity | Left F1 | Right F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v28 | 22.3849 | 2 | 0.8526 | 0.0164 | 0.0044 | 0.0332 | 0.0155 | 0.0043 | 0.3014 | 0.4578 |
| blink | 22.2812 | 2 | 0.8529 | 0.0162 | 0.0047 | 0.0322 | 0.0157 | 0.0043 | 0.2933 | 0.7736 |
| control | 22.3343 | 2 | 0.8537 | 0.0165 | 0.0041 | 0.0303 | 0.0154 | 0.0041 | 0.2740 | 0.4762 |
| mouth | 22.3242 | 3 | 0.8533 | 0.0159 | 0.0043 | 0.0319 | 0.0157 | 0.0043 | 0.4250 | 0.8257 |
| eyes | 22.2792 | 2 | 0.8558 | 0.0168 | 0.0047 | 0.0297 | 0.0156 | 0.0041 | 0.2778 | 0.6087 |

## JonKyl_0

Low-yaw PSNR covers 85 frames.

| Model | PSNR | Lag | Lip correlation | Aperture error | Near closed | Opening | Closing | Velocity | Left F1 | Right F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v28 | 17.7753 | 0 | 0.8671 | 0.0636 | 0.0081 | 0.0274 | 0.0312 | 0.0176 | 0.5000 | 0.7368 |
| blink | 17.8460 | 0 | 0.8630 | 0.0607 | 0.0079 | 0.0267 | 0.0305 | 0.0178 | 0.5882 | 0.7000 |
| control | 18.0435 | 0 | 0.8686 | 0.0600 | 0.0081 | 0.0265 | 0.0299 | 0.0175 | 0.5714 | 0.7368 |
| mouth | 17.9159 | 0 | 0.8556 | 0.0690 | 0.0079 | 0.0283 | 0.0317 | 0.0183 | 0.5000 | 0.6667 |
| eyes | 17.9028 | 0 | 0.8735 | 0.0558 | 0.0082 | 0.0254 | 0.0294 | 0.0174 | 0.5333 | 0.7000 |

## JimRisch_0

Low-yaw PSNR covers 150 frames.

| Model | PSNR | Lag | Lip correlation | Aperture error | Near closed | Opening | Closing | Velocity | Left F1 | Right F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v28 | 21.5768 | 2 | 0.8346 | 0.0304 | 0.0401 | 0.0198 | 0.0219 | 0.0123 | 0.1818 | 0.6316 |
| blink | 21.6381 | 2 | 0.8432 | 0.0279 | 0.0321 | 0.0194 | 0.0216 | 0.0124 | 0.3200 | 0.6582 |
| control | 21.7272 | 2 | 0.8402 | 0.0349 | 0.0440 | 0.0194 | 0.0214 | 0.0123 | 0.1818 | 0.5352 |
| mouth | 21.7966 | 2 | 0.8496 | 0.0262 | 0.0279 | 0.0187 | 0.0218 | 0.0125 | 0.1818 | 0.6027 |
| eyes | 21.7559 | 2 | 0.8370 | 0.0359 | 0.0480 | 0.0192 | 0.0222 | 0.0126 | 0.1818 | 0.6133 |

## JimRisch_0_blur

Low-yaw PSNR covers 150 frames.

| Model | PSNR | Lag | Lip correlation | Aperture error | Near closed | Opening | Closing | Velocity | Left F1 | Right F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v28 | 21.6252 | 2 | 0.8014 | 0.0315 | 0.0394 | 0.0194 | 0.0240 | 0.0128 | 0.2609 | 0.6316 |
| blink | 21.6749 | 2 | 0.8238 | 0.0285 | 0.0321 | 0.0187 | 0.0214 | 0.0124 | 0.2500 | 0.6585 |
| control | 21.8061 | 2 | 0.8233 | 0.0340 | 0.0446 | 0.0195 | 0.0218 | 0.0128 | 0.1818 | 0.5556 |
| mouth | 21.8512 | 2 | 0.8260 | 0.0282 | 0.0265 | 0.0180 | 0.0213 | 0.0124 | 0.1818 | 0.5753 |
| eyes | 21.8229 | 2 | 0.8190 | 0.0345 | 0.0468 | 0.0193 | 0.0228 | 0.0128 | 0.1818 | 0.6341 |
