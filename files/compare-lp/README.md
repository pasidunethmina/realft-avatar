# Three-way comparison (29 Dec 2026)

### Three-way comparison: ours (final r23a) vs GAGAvatar vs LivePortrait (29 Dec 2026 18:35)

Chain `files/compare-lp/lp3_chain.sh`; LivePortrait matted with the scorers' own segmenter (`lp_render.py --matte`),
self-reenactment with absolute motion, cross pairs with LivePortrait's default relative motion. All sets already used:
development results. Scoreboard: `files/compare-lp/lp3_scoreboard.txt`.

| | ours_r23ale | LivePortrait |
|---|---|---|
| Scoreboard vs GAGAvatar (HDTF, VFHQ 2nd look, test1; 39 scores) | 26 WIN, **1 LOSS**, 12 level | 29 WIN, **5 LOSS**, 5 level |
| face DISTS / LPIPS, HDTF / VFHQ / test1 | -12.6/-21.9, -1.3/-3.6, -16.6/-26.9 | -13.1/-19.0, -16.9/-16.8, -30.1/-46.2 |
| FVD, HDTF / VFHQ / test1 / my_video / matric_comparison | -15.3, -18.2, -4.1, +21.5, +16.7 | -29.3, -47.3, -41.7, -51.2, -31.5 |
| AED, HDTF / VFHQ / test1 | -22.8, -21.2, -45.3 | -47.7, -52.5, -58.8 |
| cross x-AED / x-APD, HDTF / VFHQ | -5.6/-11.0, -3.0/-1.9 | +26.0/+128.4 LOSS, +31.2/+288.5 LOSS |
| mouth DISTS / LPIPS vs GAGAvatar, HDTF test / VFHQ | -14.4/-9.7, -4.8/-2.7 | -17.6/-17.8, -17.7/-22.1 |
| lip-follow corr (mouth amp), HDTF test / VFHQ | 0.91 (0.98), 0.81 (0.99) | 0.95 (1.02), 0.92 (0.99) |
| receiver P95, Quadro RTX 5000 (GAGAvatar 27.15 ms) | 10.27 ms = 2.64x faster | 66.50 ms = 0.41x (2.4x slower) |

- **LivePortrait is better on same-person driving** (face appearance on VFHQ and test1, video realism everywhere,
  expression error about half of ours, mouth on VFHQ), but **fails the speed rule by far** (2.4x slower than
  GAGAvatar; the sender adds 10.5 ms of network per frame and sends about 140 B, against MediaPipe in the browser).
- **It loses on cross-reenactment** (one person driving another's photo): x-AED and x-APD are LOSSes. Partly by
  design: relative motion keeps the photo's pose and adds the driver's change, so pose distance to the driver is large.
- Our lead over GAGAvatar is unchanged by adding the third arm (26 / 1 / 12, as on 29 Dec morning).
- Reading: much of LivePortrait's lead is the driving signal (it reads every real frame with its own network). The
  expression fit (z8-z10) adds that kind of information to our 3D model; GAGAvatar given the fit gained 10-21% mouth
  DISTS/LPIPS on validation.
