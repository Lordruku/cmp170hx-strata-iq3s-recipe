# Custom `sm_80` (GA100 / CMP 170HX) Patches

This directory contains **unified diffs only** (no upstream codebases, no binaries, no model weights).

## 1. Strata `v0.2.16` (Engine `0.1.62`) Custom `sm_80` Kernels (R1–R5)

Apply on top of upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata) release `v0.2.16` (engine `0.1.62`):

| Patch file | Target file(s) | Custom `STRATA_SM80_*` flags | Summary |
|---|---|---|---|
| [`sm80-r1-r5-fused-gr.diff`](./sm80-r1-r5-fused-gr.diff) | `engine/src/kernels/cuda/fused_gr.cu`<br>`engine/include/strata/kernels/fused_gr.hpp` | `STRATA_SM80_GR_MMA=3`<br>`STRATA_SM80_GR_UP8=2` | R5 3-kernel `HC6` `bf16 mma.sync.aligned.m16n8k16` Tensor Core path (`-0.89 ms` @ `T=4`, `-1.64 ms` @ `T=6`, `0 differing`), plus R3–R4 zero-spill 8-thread `gr_up` (`STRATA_SM80_GR_MMA=3` takes precedence over `GR_UP8=2` for `T=1..8`). Paired with upstream `0.1.62` flag `STRATA_GR_V3_PF=133`. |
| [`sm80-r1-r5-iq-kernels.diff`](./sm80-r1-r5-iq-kernels.diff) | `engine/src/kernels/cuda/iq_kernels.cu` | `STRATA_SM80_GU_FAST=2`<br>`STRATA_SM80_DOWN_STAGED=2` | R4 paired `IQ3_S` gate/up+SwiGLU with 2 KB smem `iq3s_grid[512]` (`-0.60 ms/window`, bit-exact) + R2/R4 16-byte `cp.async` staged `IQ4_NL` down projection (`REG: 63, STACK: 0`, `-0.32..-0.36 ms/window`, bit-exact). |
| [`sm80-r1-r5-native-bf16.diff`](./sm80-r1-r5-native-bf16.diff) | `engine/src/kernels/cuda/native_bf16.cu` | `STRATA_SM80_MMVF_AUX=1` | R3–R4 bit-exact 513-block `STRATA_SMALL_UNR` kernel fusing 512 router rows + 1 shared-expert gate row (`NT=2..8`, eliminates 96–192 kernel launches/window). |
| [`sm80-r5-native-mmvq-q6-mma.diff`](./sm80-r5-native-mmvq-q6-mma.diff) | `engine/src/kernels/cuda/native_mmvq.cu` | `STRATA_SM80_Q6_MMA=3`<br>(with upstream `STRATA_Q6_PACKED=0`) | R5 1-warp coalesced 32-bit staging of 2 `Q6_K` blocks (`420 B`) + `int8 mma.sync.aligned.m8n8k16` (`1.46–1.78×` faster output head, `max_abs/rms = 6.1e-7`, reclaims `+497 MiB` VRAM from `STRATA_Q6_PACKED=1`). |

### Prerequisites & Build (CUDA 13.0, Native `sm_80`)

1. Clone upstream Strata `v0.2.16` and prepare the model artifacts per upstream Strata documentation:
   - Download the `IQ3_S` GGUF shards (`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001/00002-of-00002.gguf`) and BF16 `mmproj` from [`ISTA-DASLab`](https://huggingface.co/ISTA-DASLab) on Hugging Face.
   - Generate the Strata pack (`/data/strata/packs/iq3_s`), tokenizer directory, and native MTP `Q2_0` runtime (`/data/strata/mtp/rt`) using Strata's pack/MTP tooling.
   - Optional: build `strata-vision` (`build-vision/bin/strata-vision`) if enabling `--vision`.
   - If using `configs/strata.service.example`, create the `strata` service user, `/opt/strata/venv`, and `/var/log/strata/`.
2. From the root of this recipe repository, apply the four diffs and build Strata natively for `sm_80`:

```bash
RECIPE_DIR="$PWD"
STRATA_DIR="/opt/strata/Strata-0.2.16"

cd "$STRATA_DIR"
patch -p1 < "$RECIPE_DIR/patches/sm80-r1-r5-fused-gr.diff"
patch -p1 < "$RECIPE_DIR/patches/sm80-r1-r5-iq-kernels.diff"
patch -p1 < "$RECIPE_DIR/patches/sm80-r1-r5-native-bf16.diff"
patch -p1 < "$RECIPE_DIR/patches/sm80-r5-native-mmvq-q6-mma.diff"

cmake -S engine -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build -j"$(nproc)"
```

> **Note:** Every custom kernel path is guarded behind its explicit `STRATA_SM80_*` environment variable and defaults to `0` (stock behavior). You can A/B test any single optimization without recompiling.

---

## 2. `cmpunlocker` HBM2e PLM Unlock (`kernel_gsp.c`)

[`cmpunlocker-hbm2e-plm.patch`](./cmpunlocker-hbm2e-plm.patch) adds the two HBM2e FBPA privilege level mask registers (`0x009a0168U` `FBPA_MEM` and `0x009a3c7cU` `FBPA_PLL`) to `plmTable[]` inside `open-gpu-kernel-modules` (`610.57.04`) built by [`amoghmunikote/cmpunlocker`](https://github.com/amoghmunikote/cmpunlocker), allowing [`cachenetics/170tune`](https://github.com/cachenetics/170tune) to raise HBM2e `NDIV` from `64` (`1,728 MHz`, `1,700.8 GB/s`) to **`70` (`1,890 MHz`, `1,857.9 GB/s`)** live from userspace.

```bash
RECIPE_DIR="$PWD"
cd /path/to/cmpunlocker/driver/.build/open-gpu-kernel-modules-610.57.04
patch -p1 < "$RECIPE_DIR/patches/cmpunlocker-hbm2e-plm.patch"
# Rebuild nvidia.ko using cmpunlocker's build flow, reload nvidia modules, and qualify:
# sudo 170tune mclk-gate 70 4
```
