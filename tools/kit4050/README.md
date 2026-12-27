# RealFT speed kit for the RTX 4050 laptop

Times GAGAvatar against our r10 model on this laptop's GPU: same frames, alternated frame by frame, median and P95.
It is the paper's on-laptop speed number. Private: do not share or upload this folder (it holds teammates' and
licensed weights).

## 1. Setup (once, about 20-40 minutes, mostly downloads)

In PowerShell, in this folder:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

It needs the Gaussian rasterizer, a compiled CUDA extension. Either:

- **Prebuilt (easiest):** put the folder `diff_gaussian_rasterization_32d` from the SemFace 4060 kit (its `site_extras`)
  into this kit's `site_extras\` folder before running setup. Setup then skips compiling.
- **Compile it here:** install, once, then run setup:
  ```powershell
  winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
  ```
  and the **CUDA 12.8 toolkit** from <https://developer.nvidia.com/cuda-12-8-0-download-archive> (Windows, x86_64, 11,
  exe local). Open a new PowerShell afterwards. The compile itself takes about a minute.

## 2. Run

Plug the charger in, set Windows power mode to **Best performance**, close other GPU apps, then:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

About 2-5 minutes. It prints a table and writes `results\` (speed.json, log.txt, gpu.txt and one rendered frame per
model, to check the output looks right). Send back the `results` folder or paste the table.
