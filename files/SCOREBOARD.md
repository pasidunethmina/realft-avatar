# Scoreboard vs GAGAvatar on realistic video

% difference vs GAGAvatar (negative = lower score). WIN/LOSS = 95% CI wholly better/worse; ~ = not shown.
Higher is better for PSNR, SSIM, CSIM; lower for everything else. x- = cross-reenactment. All sets are already used: development results, not a clean test.

## ours_r23ale: 26 wins, 1 losses, 12 level, 39 scores  ->  not yet: 1 loss(es)

| score | HDTF (20 speakers) | VFHQ (49 clips) | phone clip test1 |
|---|---|---|---|
| face DISTS | -12.6 WIN | -1.3 ~ | -16.6 WIN |
| face LPIPS | -21.9 WIN | -3.6 WIN | -26.9 WIN |
| psnr | +1.5 WIN | +0.2 ~ | +0.9 WIN |
| ssim | +0.7 ~ | -0.6 LOSS | +0.3 WIN |
| lpips | -9.6 WIN | -0.4 ~ | -6.9 WIN |
| csim | +2.0 WIN | +1.7 WIN | +2.0 WIN |
| aed | -22.8 WIN | -21.2 WIN | -45.3 WIN |
| apd | -15.4 WIN | -2.8 ~ | +2.9 ~ |
| akd | -18.0 WIN | -9.0 WIN | -15.9 WIN |
| x-csim | +3.4 WIN | +6.9 WIN |  |
| x-aed | -5.6 ~ | -3.0 ~ |  |
| x-apd | -11.0 WIN | -1.9 ~ |  |
| FID | -36.2 WIN | -1.8 ~ | -31.0 WIN |
| FVD | -15.3 ~ | -18.2 WIN | -4.1 ~ |

## liveportrait: 29 wins, 5 losses, 5 level, 39 scores  ->  not yet: 5 loss(es)

| score | HDTF (20 speakers) | VFHQ (49 clips) | phone clip test1 |
|---|---|---|---|
| face DISTS | -13.1 WIN | -16.9 WIN | -30.1 WIN |
| face LPIPS | -19.0 WIN | -16.8 WIN | -46.2 WIN |
| psnr | -8.6 LOSS | +1.2 ~ | -1.2 ~ |
| ssim | -1.0 ~ | -0.5 ~ | +0.2 ~ |
| lpips | -37.3 WIN | -28.9 WIN | -26.5 WIN |
| csim | +2.0 WIN | +3.2 WIN | +4.4 WIN |
| aed | -47.7 WIN | -52.5 WIN | -58.8 WIN |
| apd | -57.3 WIN | -63.6 WIN | -25.0 WIN |
| akd | -57.1 WIN | -31.0 WIN | -33.3 WIN |
| x-csim | +4.5 WIN | +29.7 WIN |  |
| x-aed | +26.0 LOSS | +31.2 LOSS |  |
| x-apd | +128.4 LOSS | +288.5 LOSS |  |
| FID | -17.3 WIN | -23.2 WIN | -69.8 WIN |
| FVD | -29.3 WIN | -47.3 WIN | -41.7 WIN |

Speed (RTX 4050 laptop, P95 per frame): GAGAvatar 37.5 ms, r10 10.3 ms (3.65x), r15 = r20a = r23a (final, same network) 13.1 ms (2.87x; 28 Dec, 300 frames interleaved). Rule: at least 2.7x GAGAvatar, i.e. P95 at most ~13.9 ms.
