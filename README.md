# CMP 170HX (`sm_80`) + Strata `IQ3_S` Inference Optimization Recipe

> **English** · [繁體中文 (香港)](README.zh-HK.md) · [Русский](README.ru.md) · [Interactive Showcase (GitHub Pages)](https://lordruku.github.io/cmp170hx-strata-iq3s-recipe/)

**`220.9 tok/s`** `<think>` · **`202.4 tok/s`** Russian · **`201.7 tok/s`** C (`210.9 tok/s` @ fixed `T=4`) · **`185.4 tok/s`** Python · **`1,857.9 GB/s`** HBM2e (`NDIV=70`) · **100% Resident MoE (`24,576 / 24,576` experts)** @ **152K `int8` KV** · **`249.5 W`** (`250 W` PL).

A reproducible systems engineering recipe packaging custom `sm_80` R1–R5 CUDA & Tensor Core kernel diffs, live HBM2e `NDIV=70` PLM unlock integration, sanitized configs, and benchmark scripts for serving **Qwen3.8-Flash-Next GSQ-RCO `IQ3_S`** on a single **NVIDIA CMP 170HX (GA100 Ampere, `sm_80`, 70 SM, 64 GiB HBM2e)** with **Strata `v0.2.16` (engine `0.1.62`)**.

---

## 1. Executive Summary & Hardware Configuration

On a 70-SM GA100 card with 64 GiB HBM2e sitting behind PCIe 2.0 ×16, sparse MoE decoding is simultaneously **HBM2e-bandwidth-bound**, **CUDA-graph launch-latency-sensitive**, and **highly sensitive to 70-SM wave quantization**. Every optimization in this repository was engineered, parity-verified (`100% bit-exact` or `≤ 6.1e-7` RMS on MMA), and validated end-to-end on `2026-11-21` across four representative workloads: C systems code, Python, Russian technical prose, and high-effort `<think>` reasoning.

| Component | Production Configuration & Verified Telemetry |
|---|---|
| **GPU** | **NVIDIA CMP 170HX** (GA100 Ampere, `sm_80`, 70 SM), **64 GiB HBM2e**, PCIe 2.0 ×16 |
| **HBM2e Tuning** | **`NDIV=70` @ `1,890 MHz`** → **`1,857.9 GB/s`** real `mem_probe` bandwidth (vs `1,700.8 GB/s` stock `NDIV=64` @ `1,728 MHz`, **`+9.24%` / `+157.1 GB/s`**, latency `248.69 → 243.05 ns`). Qualified via `170tune mclk-gate 70 4`: **4/4 full `61,376 MiB` sweeps + `17,856` GEMM `compute_check`, 0 bad elements, 0 ECC/Xid errors**. |
| **Clocks & Power** | `250 W` PL (`-pm 1 -pl 250`), SM lock **`1,695 MHz`** (`-lgc 1695,1695`), `170tune` VF undervolt offset **`+200 MHz`** (`1,665–1,680 MHz` sustained at `249.5 W`). |
| **Host Platform** | Intel Xeon E5-2680 v4 (14C / 28T, `performance` governor), 32 GiB DDR4 ECC (`7.9–8.1 GiB` RSS with `MALLOC_ARENA_MAX=2`, down from `22.8 GiB` RSS + `5.1 GiB` swap), 256 GB NVMe (`--ple-io direct`). |
| **Inference Engine** | **Strata `v0.2.16` (engine `0.1.62`)** compiled natively for `sm_80` (CUDA 13.0) + 4 unified custom `sm_80` R1–R5 patches (`patches/`) + optional native CUDA `strata-vision` (`1,351 MiB` VRAM, `2.3 s` start). |
| **Model** | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` — **`IQ3_S`** (`3.66 bpw`, GSQ + RCO 2,048-sample calibration). |
| **Speculative Drafter** | Native **MTP `Q2_0`** (`"drafting": "mtp"`, `--spec 5 --spec-min-p 0.5 --mtp-q4 all --mtp-hnorm stream`, `draft_vocab: "cyrillic"`, 24,576 tokens RU + EN + code). |
| **Context & Residency** | **`155,648` tokens (152K, lossless `--kv int8`)**, **`24,576 / 24,576` (100%) routed experts resident in HBM2e**, **`0.0 MB` disk/PCIe paging**, zero-doorbell CUDA graph replay, **`6,387 MiB` (`6.24 GiB`) free VRAM** (`~2.6 GiB` headroom over a `3.6 GiB` co-resident GPU workload). |

---

## 2. Benchmark Progression (`0.1.59.1` → `R5 Tensor Cores + --spec 5`)

Measured `2026-11-21` warm at greedy decoding (`temperature=0.0`, 256-token budget) on the same CMP 170HX card. Machine-readable dataset: [`benchmarks/results.json`](benchmarks/results.json).

| Metric | Baseline (`0.1.59.1`, `262K`, `91.4%` exp., `cvec=1`) | Stock `0.1.62` (`152K`, `100%` exp., `cvec=0`) | `sm_80` R1–R3 (`NDIV=64`) | `sm_80` R4 + `NDIV=70` (`1,890 MHz`) | **R5 Tensor Cores (`GR_MMA=3` + `Q6_MMA=3` + `--spec 5` + `NDIV=70`)** | Gain (R5 vs R1–R3 / vs `0.1.59.1`) |
|---|---|---|---|---|---|---|
| **C Code (`c_code`, 256 tok)** | `131.9 tok/s` | `167.5–176.6 tok/s` | `176.9–177.0 tok/s` | `189.3–189.4 tok/s` | **`201.1–201.7 tok/s`** *(fixed `T=4`: **`210.9 tok/s`**)* | **+14.0% / +52.9%** |
| **Python (`py_code`, 256 tok)** | `134.9 tok/s` | `160.0–179.0 tok/s` | `159.7–160.5 tok/s` | `173.4–175.2 tok/s` | **`181.1–185.4 tok/s`** | **+15.5% / +37.4%** |
| **Russian (`ru_text`, 256 tok)** | `118.8 tok/s` | `162.6–163.1 tok/s` | `163.2–164.9 tok/s` | `178.8–178.9 tok/s` | **`193.2–202.4 tok/s`** | **+22.7% / +70.4%** |
| **Reasoning `<think>` (`high`)** | `136.4 tok/s` | `165.3 tok/s` | `187.4 tok/s` | `198.2 tok/s` | **`220.9 tok/s`** *(EOS @ ~238 tok, `1,077.5 ms`, `12.39 ms/window`)* | **+17.9% / +61.9%** |
| **HBM2e Bandwidth (`mem_probe`)** | `1,700.8 GB/s` | `1,700.8 GB/s` | `1,700.8 GB/s` | `1,857.9 GB/s` | **`1,857.9 GB/s`** (`NDIV=70`, `1,890 MHz`) | **+9.24% (+157.1 GB/s)** |
| **Experts Resident in VRAM** | `22,472 / 24,576` (`91.4%`) | `24,576 / 24,576` (`100%`) | `24,576 / 24,576` (`100%`) | `24,576 / 24,576` (`100%`) | **`24,576 / 24,576` (`100%`, `0.0 MB` paging)** | **Zero PCIe/NVMe stalls** |
| **Free VRAM (steady-state)** | `6,481 MiB` | `6,211–6,377 MiB` | `5,659–5,883 MiB` | `5,909 MiB` | **`6,387 MiB`** *(`+478 MiB` net vs R4; `Q6_PACKED=0` reclaimed `+497 MiB`)* | **`6.24 GiB` free (`~2.6 GiB` over `3.6 GiB` load)** |
| **Board Power (`250 W` PL)** | `250 W` | `249 W` | `238–246 W` | `244 W` | **`249.5 W`** (`1,665 MHz`) | **Within 250 W PL** |

> **Notes:** Stock `0.1.62` Python exhibited high run-to-run MTP acceptance variance (`160.0–179.0 tok/s`), whereas `R1–R3` (`159.7–160.5`) and `R4` (`173.4–175.2`) tightened variance significantly before `R5` reached `181.1–185.4 tok/s`. On `<think>`, greedy generation stopped at natural EOS (~238 tokens in `1,077.5 ms`) within the 256-token cap.

---

## 3. Custom `sm_80` CUDA & Tensor Core Kernels (R1–R5)

All custom kernels live as clean unified diffs in [`patches/`](patches/) and are opt-in via `STRATA_SM80_*` environment flags (`configs/env-flags.sh`), preserving stock behavior when unset.

| Stage | Flag & Patch | Kernel Architecture | Measured Impact & Parity |
|---|---|---|---|
| **R5** | `STRATA_SM80_GR_MMA=3`<br>([`sm80-r1-r5-fused-gr.diff`](patches/sm80-r1-r5-fused-gr.diff)) | 3-kernel `HC6` Hyper-Connections path (`sm80_gr_norm_bf16` + `sm80_gr_down_mma_v2` + `sm80_gr_up_mma`) using **`bf16 mma.sync.aligned.m16n8k16`**. Splits FP32 activations into exact 2-component `xs_hi + xs_lo` once into GA100's hot 40 MB L2 cache and feeds `uint4` weights straight into `mma` without shuffles — making `T=1..8` cost nearly the same as `T=1` (takes precedence over `GR_UP8=2` for `T=1..8`). | **`-0.89 ms/window`** @ `T=4` (`33.20 → 24.30 µs`), **`-1.64 ms`** @ `T=6` (`44.22 → 27.09 µs`), **`+13.3 tok/s`**, **`0 differing`** in `gr_v3_screen`. |
| **R5** | `STRATA_SM80_Q6_MMA=3` + `STRATA_Q6_PACKED=0`<br>([`sm80-r5-native-mmvq-q6-mma.diff`](patches/sm80-r5-native-mmvq-q6-mma.diff)) | `sm80_q6_k_mma_v3_kernel`: 1-warp/block coalesced 32-bit staging of 2 `Q6_K` blocks (`420 B = 105 uint32_t`) in `smem` + hardware **`int8 mma.sync.aligned.m8n8k16`** (`K=16` aligns exactly with `Q6_K`'s 16-element sub-block scale). Adaptive dispatcher in `native_mmvq_il` accelerates dense `4096..10240` matrices (`1.20–1.50×`) and the `248,320 × 2,560` output head (`547 µs` vs `796–1,007 µs`, `1.46–1.78×`). | **`-0.50 ms/window`** (**`+7.4 tok/s`**), **`+497 MiB`** reclaimed from `STRATA_Q6_PACKED=1` (net `+478 MiB` vs R4), **`max_abs/rms = 6.1e-7`**. |
| **R5** | `--spec 5` + `STRATA_SPEC_COST=1` | Once Hyper-Connections and `Q6_K` run on `N=8` Tensor Cores, stepping from `T=4` to `T=5` tokens per verify window becomes nearly free, unlocking higher net tokens/window across every domain. | **`+8 to +23 tok/s`** (`c_code 201.7`, `ru_text 202.4`, `think_hi 220.9 tok/s`). |
| **R4** | `STRATA_SM80_GU_FAST=2`<br>([`sm80-r1-r5-iq-kernels.diff`](patches/sm80-r1-r5-iq-kernels.diff)) | `sm80_gu_swiglu_iq3s_fast512_kernel<false>`: stages only `iq3s_grid[512]` (`2 KB`, 1 load/thread at block prologue, 0 inner barriers) and decodes `gate` + `up` `IQ3_S` weight pairs jointly (`l0 = 0,2,4,6`), halving `xq` activation loads (`u0, u1, d8`) and removing 80 global `LDG` lookups per loop. | **`-0.60 ms/window`** (`96.5 → 83.9 µs/layer` @ `T=4`), **100% bit-exact**. |
| **R2+R4** | `STRATA_SM80_DOWN_STAGED=2`<br>([`sm80-r1-r5-iq-kernels.diff`](patches/sm80-r1-r5-iq-kernels.diff)) | `sm80_down_iq4nl_staged_ed_kernel`: 16-byte `cp.async.ca.shared.global` staging of 32 `IQ4_NL` rows (`11,520 B = 720 uint4`) overlapped with conflict-free 4-warp-pair `ed_stage_entry<20, false>`. Eliminated `48 B` local stack spill (`13 STL + 3 LDL → 0`, **`REG: 63, STACK: 0`**). | **`-0.32 to -0.36 ms/window`** (`+3..+7 tok/s`), **100% bit-exact**. |
| **R3+R4** | `STRATA_SM80_GR_UP8=2` (with upstream `STRATA_GR_V3_PF=133`)<br>([`sm80-r1-r5-fused-gr.diff`](patches/sm80-r1-r5-fused-gr.diff)) | 8 threads/row (`5` hoisted `uint4`, 100% active warp lanes) with `__launch_bounds__(256, 3)` removing `40 B` stack spill (`REG: 80, STACK: 0`), paired with upstream `0.1.62` 70-SM 1-wave `RB=true` `gr_down_v3` (`84` blocks for `T=2..3`, `44` blocks for `T>=4`). | **`-0.75 to -0.84 ms/window`** (`38.91 → 33.36 µs` @ `T=4`), **100% bit-exact**. |
| **R3+R4** | `STRATA_SM80_MMVF_AUX=1`<br>([`sm80-r1-r5-native-bf16.diff`](patches/sm80-r1-r5-native-bf16.diff)) | `sm80_bf16_f32_mmvf_multi_aux_kernel<2..8>`: 513-block `STRATA_SMALL_UNR` kernel computing 512 router rows + 1 shared-expert gate row in one launch (`REG: 32..42, STACK: 0`, `0 KB` smem). | **`-0.13 to -0.65 ms/window`** (**`-96 to -192` kernel launches/window**), **100% bit-exact**. |

Upstream `0.1.62` decode fusions enabled alongside R1–R5: `STRATA_LFUSE=1`, `STRATA_QFUSE=1`, `STRATA_Q8_PACKED=1`, `STRATA_FUSE_DECODE=1`, `STRATA_VERIFY_QDEDUP=1`, `STRATA_GR_V3=1`, `STRATA_GR_V3_PF=133`, `STRATA_QSA_SPLIT_ATTN=1`, plus `STRATA_EMBED_VRAM=1` (`322 MiB` embeddings pinned in HBM2e).

---

## 4. Negative Results — What Failed & Why on 70-SM GA100

Knowing which seemingly clever optimizations **lose** on a 70-SM GA100 (`sm_80`) saved days of chasing dead ends. Every rejected idea below was implemented, profiled, and systematically discarded:

| Rejected Optimization | Measured Regression | Architectural Root Cause on GA100 (70 SM, 40 MB L2) |
|---|---|---|
| **80-block kernels (`gr_up_v3_q32_kernel`, `STRATA_HC_PERSIST=2`)** | **`+0.66 to +0.85 ms/window` slower** | **70-SM tail-wave quantization (`70 + 10`):** at 1 block/SM, 80 blocks split into two waves where **60 of 70 SMs sit idle** during wave 2 (and stall on 96 global `grid_sync` barriers in persistent mode). |
| **Heavy smem weight staging (`STRATA_SM80_GU_STAGED=1/2/3`, `STRATA_SM80_GU_ED=1`)** | **`+0.05 to +0.37 ms/window` slower** | **40 MB L2 (`~5 TB/s`) beats heavy `smem`:** unlike compact `IQ4_NL` (`11.5 KB`/blk), 32 gate + 32 up `IQ3_S` rows consume **`70.4 KB`/blk** (`6.1×` larger). Writing/reading `70.4 KB` through `smem` + two `__syncthreads()` on 512 threads loses to direct L1/L2 caching of `11 KB` `X` + `4 KB` `iq3s_grid`. |
| **Aggressive register hoisting (`STRATA_SM80_GR_UP8=3`, `STRATA_GR_V3_PF=3`)** | **`+0.35 to +0.51 ms/window` slower** | **Register cliff `> 64 regs/thread`:** hoisting `ppv[5][4]` (+20 regs) or `wq[10]` (+40 regs on top of `40 KB` dynamic `smem`) collapses occupancy from 4 blocks/SM down to 1–2 blocks/SM. |
| **Built-in `int8` HC (`STRATA_HC_REQ8=1`, `STRATA_HC_Q8=1`)** | **`-10% to -18%` slower** | `dot8q` in `fused_gr.cu` unpacks `int8 → float` byte-by-byte into scalar FMA without hardware `dp4a`, burning more ALU cycles than reading `BF16`. |
| **Built-in `STRATA_EXPDEC*` & `STRATA_SM80_MMVF_AUX=2`** | **`+0.32 ms` / `+0.7 to +1.2 ms` slower** | `STRATA_GU_SWIGLU=1` bypasses `expdec_gu` while `expdec_d20` still issues 2-byte global `IQ4_NL` reads; `MMVF_AUX=2` (`40 KB` smem + `__syncthreads()`, 1 ULP drift) loses to zero-smem bit-exact `MMVF_AUX=1`. |
| **`STRATA_GR_V3_QFUSE=1/2`, `STRATA_MMVF_ROWS`, `STRATA_SH_STREAM`, `STRATA_FUSE_HEAD_GR`** | **`+0.07 to +0.46 ms/window` slower / logit corruption** | `STRATA_QIL=1` already requires interleaved `xil_`, `gr_q8_tail` `__threadfence()` + atomics stall the `gr_up` pipeline, `STRATA_SH_STREAM=1` inserts 96 event pairs contending for the same 70 SMs, and `STRATA_FUSE_HEAD_GR=1` causes logit corruption on CUDA. |
| **Tuned `DFlash2` (`q4_0-selq4.pack`, 3 configs) vs Native `MTP Q2_0`** | **`-10% to -23.3%` slower on RU & `<think>`** | Tested across 3 configs (`--spec 6 conf 0.35`, `native head`, `--spec 8 conf 0.70`): native `MTP Q2_0` (`cyrillic`, ~`1.00 ms/window`, `80–88.6%` acceptance) won every suite (`RU: 152.7 vs 117.2–122.5`, `<think>: 155.2 vs 137.7–144.0`). |
| **`--kv k8v4` & `--ple-io mmap`** | **`-10.8%` / `-61.9%` 7K prefill** | At 152K on 64 GiB HBM2e, lossless `--kv int8` already leaves `6.24 GiB` (`6,387 MiB`) free (`k8v4` slows 7K prefill `3,885 → 3,467 tok/s`); `--ple-io mmap` collapses 7K prefill `2.6×` (`3,885 → 1,478.8 tok/s`) vs `direct` + `--ple-row-cache 8388608`. |
| **Optional projection vector (`experimental_speed_projection=1`)** | **`+15%` code PPL regression & `-9.2% to -15.3%` MTP throughput when enabled** | Disabling the optional projection vector (`cvec=0`) preserves code quality, raises MTP acceptance from `64.3–71.7%` to `75.7–80.9%`, and gains `+10.1% to +18.1%` tok/s (`py_code 146.3 → 170.6`, `ru_text 138.1 → 163.1`, `<think> 144.3 → 165.3`, `decode_7k 148.1 → 163.1 tok/s`). |

---

## 5. Live HBM2e `NDIV=70` Tuning (`1,857.9 GB/s`, 0 Errors)

By default, CMP 170HX locks FBPA privilege level masks (PLMs), capping HBM2e at `NDIV=64` (`1,728 MHz`, `1,700.8 GB/s`).

1. Apply [`patches/cmpunlocker-hbm2e-plm.patch`](patches/cmpunlocker-hbm2e-plm.patch) to `kernel_gsp.c` inside `open-gpu-kernel-modules 610.57.04` (from `cmpunlocker`) to expose `0x009a0168U` (`FBPA_MEM`) and `0x009a3c7cU` (`FBPA_PLL`) in `plmTable[]`.
2. Rebuild and live-reload `nvidia.ko` (zero reboot required when GPU processes are stopped). Verify `MEM PLM 0xFFFFFFFF` / `PLL PLM 0xFFFFFFDF` via `fbpa_regs`.
3. Install [`170tune`](https://github.com/cachenetics/170tune), snapshot stock registers, and **strictly qualify** your individual silicon before persisting:

```bash
sudo 170tune preflight
sudo 170tune snapshot-stock
# 4 full 61,376 MiB VRAM read/write sweeps + 17,856-GEMM bit-exact compute_check:
sudo 170tune mclk-gate 70 4
sudo 170tune gate 200 1695 4
# Expected verification: "GATED: mclk70 passed 4/4 sweeps + compute" (0 ECC / 0 Xid in dmesg)
```

4. Persist the qualified profile using [`configs/170tune-persist.conf.example`](configs/170tune-persist.conf.example) (`NDIV=70`, `OFFSET=200`, `CLK=1695`).

---

## 6. Reproducible Quick-Start

1. **Prepare upstream Strata & model artifacts** — clone [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.16`), download the `IQ3_S` GGUF shards + BF16 `mmproj` from [`ISTA-DASLab`](https://huggingface.co/ISTA-DASLab), generate the Strata pack and MTP `Q2_0` runtime per upstream docs, then apply the 4 `sm_80` patches and build natively (`-DCMAKE_CUDA_ARCHITECTURES=80`, CUDA 13.0) — see [`patches/README.md`](patches/README.md).
2. **Prepare configs & launch server (Terminal 1)**:
   - Copy [`configs/strata-iq3_s.json`](configs/strata-iq3_s.json) and adjust paths to your GGUF shards, Strata pack, MTP runtime, and optional `strata-vision` binary.
   - Install [`configs/strata.service.example`](configs/strata.service.example) as `/etc/systemd/system/strata.service` (after creating the `strata` user, `/opt/strata/venv`, and `/var/log/strata/`), or export the 44 verified flags directly in a shell with `source configs/env-flags.sh` and start `server.py`.
3. **Run the zero-dependency reproducible benchmark suite (Terminal 2)**:

```bash
python3 benchmarks/bench_strata.py \
  --base-url http://127.0.0.1:5000 \
  --model qwen3.8-flash-next-iq3_s \
  --runs 2 \
  --with-prefill \
  --output my-cmp170hx-run.json
```

---

## 7. Repository Structure

```text
cmp170hx-strata-iq3s-recipe/
├── README.md                              # English primary guide
├── README.zh-HK.md                        # Traditional Chinese (Hong Kong) technical guide
├── README.ru.md                           # Russian technical guide
├── CITATION.cff                           # Citation metadata
├── LICENSE                                # MIT License (2026 Dmitrii Alekhin)
├── configs/
│   ├── strata-iq3_s.json                  # Sanitized production Strata config template (152K int8, MTP --spec 5)
│   ├── env-flags.sh                       # Sourceable 44 verified STRATA_* & allocator flags
│   ├── strata.service.example             # Production systemd service template
│   └── 170tune-persist.conf.example       # Qualified CMP 170HX HBM2e + VF profile template
├── patches/
│   ├── README.md                          # Prerequisites, patch application & sm_80 CMake build instructions
│   ├── sm80-r1-r5-fused-gr.diff           # R3-R5: GR_MMA=3 (bf16 mma HC6) & GR_UP8=2
│   ├── sm80-r1-r5-iq-kernels.diff         # R2/R4: GU_FAST=2 (IQ3_S) & DOWN_STAGED=2 (cp.async IQ4_NL)
│   ├── sm80-r1-r5-native-bf16.diff        # R3-R4: MMVF_AUX=1 (513-blk router + shared-expert gate)
│   ├── sm80-r5-native-mmvq-q6-mma.diff    # R5: Q6_MMA=3 (int8 mma Q6_K, reclaims +497 MiB VRAM)
│   └── cmpunlocker-hbm2e-plm.patch        # kernel_gsp.c FBPA_MEM/FBPA_PLL PLM unlock
├── benchmarks/
│   ├── results.json                       # Sanitized machine-readable progression & ablation dataset
│   └── bench_strata.py                    # Stdlib-only OpenAI-compatible benchmark harness
└── docs/                                  # Tri-lingual GitHub Pages showcase (EN | 繁體中文 | RU)
    ├── index.html
    ├── styles.css
    └── app.js
```

---

## 8. Upstream Attribution & Scope

This repository packages **custom `sm_80` kernel patches, HBM2e PLM unlock integration, systematic A/B + negative-result benchmarking, and production tuning configs** authored by **Dmitrii Alekhin**. Full credit for the foundational upstream projects belongs to their respective authors:

- **Strata Inference Engine (`v0.2.16` / `0.1.62`)**: [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (MIT License)
- **Model & Quantization**: Qwen Team & [`ISTA-DASLab`](https://huggingface.co/ISTA-DASLab) (`Qwen3.8-Flash-Next-GSQ-RCO-GGUF`, `IQ3_S`)
- **CMP 170HX Driver Unlock**: [`amoghmunikote/cmpunlocker`](https://github.com/amoghmunikote/cmpunlocker) (with BAR1 64 GiB credit to `asm64-hooligan`)
- **Live Userspace Clock / HBM2e Qualification**: [`cachenetics/170tune`](https://github.com/cachenetics/170tune)
- **CMP 170HX Community**: [`cmp.wiki`](https://cmp.wiki/)

---

## 9. Author & Contact

**Dmitrii Alekhin**  
Email: [DmitryAlekhinUS@gmail.com](mailto:DmitryAlekhinUS@gmail.com)  
License: [MIT](LICENSE)
