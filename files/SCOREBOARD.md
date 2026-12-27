# Scoreboard vs GAGAvatar on realistic video

% difference vs GAGAvatar (negative = lower score). WIN/LOSS = 95% CI wholly better/worse; ~ = not shown.
Higher is better for PSNR, SSIM, CSIM; lower for everything else. x- = cross-reenactment. All sets are already used: development results, not a clean test.

## ours_r15: 19 wins, 2 losses, 4 level, 25 scores  ->  not yet: 2 loss(es), too few scores to judge

| score | HDTF (20 speakers) | VFHQ (49 clips) | phone clip test1 |
|---|---|---|---|
| face DISTS | -8.4 WIN |  | -3.3 WIN |
| face LPIPS | -18.3 WIN |  | -8.1 WIN |
| psnr | +1.3 WIN |  | +0.5 WIN |
| ssim | +0.8 WIN |  | +0.1 WIN |
| lpips | -6.0 WIN |  | -0.3 ~ |
| csim | +1.8 WIN |  | +0.4 WIN |
| aed | -25.4 WIN |  | -43.7 WIN |
| apd | -9.3 WIN |  | +19.4 LOSS |
| akd | -14.3 WIN |  | -7.9 WIN |
| x-csim | +3.2 WIN |  |  |
| x-aed | -7.7 WIN |  |  |
| x-apd | -9.4 WIN |  |  |
| FID | +1.3 ~ |  | +0.7 ~ |
| FVD | +16.6 ~ |  | +54.8 LOSS |

## ours_r15g: 18 wins, 2 losses, 5 level, 25 scores  ->  not yet: 2 loss(es), too few scores to judge

| score | HDTF (20 speakers) | VFHQ (49 clips) | phone clip test1 |
|---|---|---|---|
| face DISTS | -7.9 WIN |  | -3.3 WIN |
| face LPIPS | -16.6 WIN |  | -7.8 WIN |
| psnr | +1.1 WIN |  | +0.5 WIN |
| ssim | +0.7 WIN |  | +0.1 WIN |
| lpips | -5.6 WIN |  | -0.3 ~ |
| csim | +0.6 ~ |  | +0.2 WIN |
| aed | -22.4 WIN |  | -44.5 WIN |
| apd | -8.7 WIN |  | +18.8 LOSS |
| akd | -13.1 WIN |  | -8.0 WIN |
| x-csim | +2.6 WIN |  |  |
| x-aed | -7.1 WIN |  |  |
| x-apd | -9.2 WIN |  |  |
| FID | -3.0 ~ |  | +1.0 ~ |
| FVD | -1.4 ~ |  | +48.2 LOSS |

## ours_r15j: 18 wins, 2 losses, 5 level, 25 scores  ->  not yet: 2 loss(es), too few scores to judge

| score | HDTF (20 speakers) | VFHQ (49 clips) | phone clip test1 |
|---|---|---|---|
| face DISTS | -7.3 WIN |  | -3.8 WIN |
| face LPIPS | -15.7 WIN |  | -8.0 WIN |
| psnr | +1.1 WIN |  | +0.5 WIN |
| ssim | +0.7 WIN |  | +0.1 WIN |
| lpips | -5.5 WIN |  | -0.2 ~ |
| csim | +0.2 ~ |  | +0.2 WIN |
| aed | -21.2 WIN |  | -42.3 WIN |
| apd | -8.6 WIN |  | +18.0 LOSS |
| akd | -11.8 WIN |  | -8.3 WIN |
| x-csim | +2.4 WIN |  |  |
| x-aed | -6.5 WIN |  |  |
| x-apd | -9.4 WIN |  |  |
| FID | -4.5 ~ |  | -0.1 ~ |
| FVD | -1.5 ~ |  | +40.5 LOSS |

Speed (RTX 4050 laptop, P95 per frame): GAGAvatar 37.5 ms, r10 10.3 ms (3.65x). A bigger refiner must stay under ~17 ms to keep 2x.
