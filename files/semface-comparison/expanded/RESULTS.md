# Lightweight versus SemFace

Both receivers replayed the same saved driving motion and reference frame. Lower DISTS, LPIPS and aperture MAE are better. Higher PSNR and blink F1 are better.

| Clip | Receiver | DISTS | LPIPS | 0–5° PSNR | Mouth MAE | Closing MAE | Blink F1 L/R |
|---|---|---:|---:|---:|---:|---:|---:|
| BillCassidy0_0 | lightweight | 0.1193 | 0.1127 | 16.5787 | 0.0266 | 0.0178 | 0.143 / 0.000 |
| BillCassidy0_0 | semface | 0.1240 | 0.1112 | 15.9184 | 0.0595 | 0.0175 | 0.745 / 0.708 |
| DeanPhillips_0 | lightweight | 0.1455 | 0.1420 | 18.2075 | 0.0605 | 0.0314 | 0.000 / 0.222 |
| DeanPhillips_0 | semface | 0.1353 | 0.1286 | 17.6528 | 0.0736 | 0.0274 | 0.353 / 0.455 |
| DianaDeGette0_0 | lightweight | 0.1636 | 0.2062 | 20.9423 | 0.0994 | 0.0400 | 0.769 / 0.653 |
| DianaDeGette0_0 | semface | 0.1457 | 0.2147 | 18.7837 | 0.1070 | 0.0363 | 0.731 / 0.700 |
| DonaldMcEachin_0 | lightweight | 0.1419 | 0.1365 | 17.8855 | 0.0389 | 0.0222 | 0.000 / 0.000 |
| DonaldMcEachin_0 | semface | 0.1346 | 0.1105 | 17.3071 | 0.0411 | 0.0176 | 0.667 / 0.500 |
| EliotEngel_0 | lightweight | 0.1438 | 0.1252 | 17.8551 | 0.0378 | 0.0225 | 0.000 / 0.000 |
| EliotEngel_0 | semface | 0.1226 | 0.1008 | 16.8371 | 0.0228 | 0.0164 | 0.000 / 0.000 |
| JebHensarling0_0 | lightweight | 0.0885 | 0.0670 | 22.0554 | 0.0386 | 0.0211 | 0.000 / — |
| JebHensarling0_0 | semface | 0.0940 | 0.0695 | 20.2282 | 0.0829 | 0.0225 | 0.286 / 0.000 |
| JimRisch_0 | lightweight | 0.1309 | 0.1025 | 21.5657 | 0.0274 | 0.0209 | 0.182 / 0.640 |
| JimRisch_0 | semface | 0.1305 | 0.0996 | 19.3715 | 0.0382 | 0.0191 | 0.556 / 0.745 |
| JoeManchin_0 | lightweight | 0.1010 | 0.0849 | 23.5483 | 0.0413 | 0.0211 | 0.556 / 0.600 |
| JoeManchin_0 | semface | 0.0992 | 0.0736 | 24.2187 | 0.0403 | 0.0193 | 0.615 / 0.634 |
| JohnBarrasso0_0 | lightweight | 0.0982 | 0.0759 | 21.6537 | 0.0404 | 0.0248 | 0.545 / 0.667 |
| JohnBarrasso0_0 | semface | 0.0918 | 0.0710 | 20.7573 | 0.0389 | 0.0196 | 0.429 / 0.217 |
| JohnBoozman_0 | lightweight | 0.1287 | 0.1004 | 19.9855 | 0.0518 | 0.0206 | 0.889 / 0.737 |
| JohnBoozman_0 | semface | 0.1250 | 0.0845 | 20.5134 | 0.0425 | 0.0207 | 0.607 / 0.698 |
| JonKyl_0 | lightweight | 0.1245 | 0.0978 | 17.7685 | 0.0639 | 0.0292 | 0.533 / 0.737 |
| JonKyl_0 | semface | 0.1163 | 0.0895 | 17.7650 | 0.0704 | 0.0295 | 0.571 / 0.552 |
| KatieHill_0 | lightweight | 0.1592 | 0.1804 | 18.0981 | 0.0425 | 0.0216 | 0.800 / 0.800 |
| KatieHill_0 | semface | 0.1522 | 0.1793 | 17.5595 | 0.0510 | 0.0186 | 0.759 / 0.720 |
| KirstenGillibrand_0 | lightweight | 0.1158 | 0.1027 | 22.9718 | 0.0451 | 0.0251 | 0.842 / 0.800 |
| KirstenGillibrand_0 | semface | 0.1290 | 0.1092 | 22.6271 | 0.0392 | 0.0221 | 0.762 / 0.718 |
| NanHayworth_0 | lightweight | 0.1627 | 0.1764 | 20.0823 | 0.0459 | 0.0417 | 0.612 / 0.522 |
| NanHayworth_0 | semface | 0.1867 | 0.2062 | 19.1852 | 0.0604 | 0.0282 | 0.585 / 0.600 |
| RichardShelby_0 | lightweight | 0.0989 | 0.0632 | 23.4591 | 0.0716 | 0.0294 | 0.667 / 0.700 |
| RichardShelby_0 | semface | 0.0950 | 0.0702 | 22.4649 | 0.0836 | 0.0352 | 0.615 / 0.588 |
| ScottPeters0_0 | lightweight | 0.1163 | 0.0788 | 20.7139 | 0.0393 | 0.0352 | 0.818 / 0.727 |
| ScottPeters0_0 | semface | 0.1109 | 0.0723 | 19.6338 | 0.0503 | 0.0314 | 0.815 / 0.800 |
| StephanieMurphy_0 | lightweight | 0.1167 | 0.1101 | 21.6037 | 0.0688 | 0.0249 | 0.727 / 0.812 |
| StephanieMurphy_0 | semface | 0.1275 | 0.1198 | 20.4262 | 0.0746 | 0.0274 | 0.703 / 0.683 |
| TerriSewell0_0 | lightweight | 0.2078 | 0.2262 | 24.9588 | 0.0523 | 0.0377 | 0.923 / 0.923 |
| TerriSewell0_0 | semface | 0.1942 | 0.2093 | 24.9356 | 0.0797 | 0.0338 | 0.923 / 0.923 |
| matric_comparison | lightweight | 0.1497 | 0.1462 | 22.4018 | 0.0159 | 0.0165 | 0.301 / 0.293 |
| matric_comparison | semface | 0.1349 | 0.1249 | 22.6614 | 0.0144 | 0.0161 | 0.825 / 0.500 |
| my_video2 | lightweight | 0.1257 | 0.1034 | 23.6733 | 0.0185 | 0.0120 | 0.964 / 0.970 |
| my_video2 | semface | 0.1214 | 0.0973 | 22.5763 | 0.0098 | 0.0135 | 0.954 / 0.924 |
| Equal-clip mean | lightweight | 0.1319 | 0.1219 | 20.8005 | 0.0463 | 0.0258 | 0.514 / 0.569 |
| Equal-clip mean | semface | 0.1285 | 0.1171 | 20.0712 | 0.0540 | 0.0236 | 0.625 / 0.614 |

DISTS and LPIPS use every fifth valid aligned frame. The scores use the same real-frame soft mask for both arms.
