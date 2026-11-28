# CMP 170HX (`sm_80`) + Strata `IQ3_S` 推理效能優化完整方案

> [English](README.md) · **繁體中文 (香港)** · [Русский](README.ru.md) · [互動效能展示頁 (GitHub Pages)](https://lordruku.github.io/cmp170hx-strata-iq3s-recipe/)

**`220.9 tok/s`** `<think>` 推理 · **`202.4 tok/s`** 俄語技術文章 · **`201.7 tok/s`** C 程式碼（固定 `T=4` 達 **`210.9 tok/s`**） · **`185.4 tok/s`** Python · **`1,857.9 GB/s`** HBM2e 實測頻寬（`NDIV=70`） · **100% 專家常駐 VRAM（`24,576 / 24,576`）** @ **152K `int8` KV** · **`249.5 W`**（`250 W` PL）。

本倉庫整理並發佈一套可重現的單卡稀疏 MoE 底層優化配方（自研 `sm_80` R1–R5 CUDA／Tensor Core 核心補丁、免重啟 HBM2e `NDIV=70` PLM 解鎖、去敏設定檔及基準測試腳本），針對 **NVIDIA CMP 170HX（GA100 Ampere、`sm_80`、70 SM、64 GiB HBM2e）** 運行 **Strata `v0.2.16`（引擎 `0.1.62`）+ Qwen3.8-Flash-Next GSQ-RCO `IQ3_S`**。

---

## 1. 系統概覽與硬件配置

在配備 64 GiB HBM2e 但僅透過 PCIe 2.0 ×16 連接的 70-SM GA100 運算卡上，稀疏 MoE 解碼同時受制於 **HBM2e 記憶體頻寬**、**CUDA Graph 啟動延遲** 以及 **70-SM 波次量化（Wave Quantization）**。本方案每項優化均經數值一致性驗證（`100% bit-exact` 或 MMA 路徑 `max_abs/rms ≤ 6.1e-7`），並於 `2026-11-21` 完成 C 系統程式、Python、俄語技術文本及高強度 `<think>` 推理端到端基準測試。

| 組件 | 生產環境配置與實測數據 |
|---|---|
| **GPU 運算卡** | **NVIDIA CMP 170HX**（GA100 Ampere，`sm_80`，70 SM），**64 GiB HBM2e**，PCIe 2.0 ×16 |
| **HBM2e 記憶體調校** | **`NDIV=70` @ `1,890 MHz`** → `mem_probe` 實測頻寬 **`1,857.9 GB/s`**（原廠 `NDIV=64` @ `1,728 MHz` 為 `1,700.8 GB/s`，**提升 `+9.24%`／`+157.1 GB/s`**，延遲由 `248.69 → 243.05 ns`）。通過 `170tune mclk-gate 70 4` 嚴格驗證：**4/4 輪完整 `61,376 MiB` 全顯存讀寫 + `17,856` 次 GEMM `compute_check`，0 錯誤位元、0 ECC/Xid 錯誤**。 |
| **時脈與功耗** | 功耗上限 **`250 W`**（`-pm 1 -pl 250`），鎖定 SM 上限 **`1,695 MHz`**（`-lgc 1695,1695`），`170tune` VF 曲線降壓偏移 **`+200 MHz`**（持續 `1,665–1,680 MHz`，滿載 **`249.5 W`**）。 |
| **主機平台** | Intel Xeon E5-2680 v4（14C / 28T，`performance` 模式），32 GiB DDR4 ECC（配合 `MALLOC_ARENA_MAX=2` 後，RSS 由 `22.8 GiB` + `5.1 GiB` swap 降至 **`7.9–8.1 GiB`**），256 GB NVMe（`--ple-io direct`）。 |
| **推理引擎** | **Strata `v0.2.16`（引擎 `0.1.62`）** 以 CUDA 13.0 原生編譯 `sm_80` + 4 份自研 R1–R5 統一補丁（`patches/`） + 選用原生 CUDA `strata-vision`（`1,351 MiB` VRAM，`2.3 s` 啟動）。 |
| **量化模型** | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` — **`IQ3_S`**（`3.66 bpw`，GSQ + RCO 2,048 樣本校準）。 |
| **投機解碼草稿器** | 原生 **MTP `Q2_0`**（`"drafting": "mtp"`，`--spec 5 --spec-min-p 0.5 --mtp-q4 all --mtp-hnorm stream`，`draft_vocab: "cyrillic"` 共 24,576 個詞元覆蓋俄／英／程式碼）。 |
| **上下文與專家常駐** | **`155,648` tokens（152K，無損 `--kv int8`）**，**`24,576 / 24,576`（100%）路由專家常駐 HBM2e**，**`0.0 MB` 磁碟／PCIe 分頁換入**，zero-doorbell CUDA Graph 回放，穩態剩餘 **`6,387 MiB`（`6.24 GiB`）VRAM**（與 `3.6 GiB` 共駐負載並行仍餘 **`~2.6 GiB`**）。 |

---

## 2. 效能演進基準表（`0.1.59.1` → `R5 Tensor Cores + --spec 5`）

`2026-11-21` 於同一張 CMP 170HX 熱機狀態下以貪婪解碼（`temperature=0.0`，上限 256 tokens）實測；機器可讀數據見 [`benchmarks/results.json`](benchmarks/results.json)。

| 指標 | 基準線（`0.1.59.1`，`262K`，`91.4%` 專家，`cvec=1`） | 原版 `0.1.62`（`152K`，`100%` 專家，`cvec=0`） | `sm_80` R1–R3（`NDIV=64`） | `sm_80` R4 + `NDIV=70`（`1,890 MHz`） | **R5 Tensor Cores（`GR_MMA=3` + `Q6_MMA=3` + `--spec 5` + `NDIV=70`）** | R5 相對 R1–R3 / 相對 `0.1.59.1` 增幅 |
|---|---|---|---|---|---|---|
| **C 系統程式（`c_code`，256 tok）** | `131.9 tok/s` | `167.5–176.6 tok/s` | `176.9–177.0 tok/s` | `189.3–189.4 tok/s` | **`201.1–201.7 tok/s`** *（固定 `T=4`：**`210.9 tok/s`**）* | **+14.0% / +52.9%** |
| **Python 程式（`py_code`，256 tok）** | `134.9 tok/s` | `160.0–179.0 tok/s` | `159.7–160.5 tok/s` | `173.4–175.2 tok/s` | **`181.1–185.4 tok/s`** | **+15.5% / +37.4%** |
| **俄語技術文本（`ru_text`，256 tok）** | `118.8 tok/s` | `162.6–163.1 tok/s` | `163.2–164.9 tok/s` | `178.8–178.9 tok/s` | **`193.2–202.4 tok/s`** | **+22.7% / +70.4%** |
| **高強度推理 `<think>`（`high`）** | `136.4 tok/s` | `165.3 tok/s` | `187.4 tok/s` | `198.2 tok/s` | **`220.9 tok/s`** *（EOS 約 238 tok，`1,077.5 ms`，`12.39 ms/視窗`）* | **+17.9% / +61.9%** |
| **HBM2e 實測頻寬（`mem_probe`）** | `1,700.8 GB/s` | `1,700.8 GB/s` | `1,700.8 GB/s` | `1,857.9 GB/s` | **`1,857.9 GB/s`**（`NDIV=70`，`1,890 MHz`） | **+9.24% (+157.1 GB/s)** |
| **VRAM 常駐專家比例** | `22,472 / 24,576`（`91.4%`） | `24,576 / 24,576`（`100%`） | `24,576 / 24,576`（`100%`） | `24,576 / 24,576`（`100%`） | **`24,576 / 24,576`（`100%`，`0.0 MB` 分頁）** | **零磁碟／PCIe 阻塞** |
| **穩態剩餘 VRAM** | `6,481 MiB` | `6,211–6,377 MiB` | `5,659–5,883 MiB` | `5,909 MiB` | **`6,387 MiB`** *（較 R4 淨增 `+478 MiB`；`Q6_PACKED=0` 釋放 `+497 MiB`）* | **`6.24 GiB` 剩餘（共駐 `3.6 GiB` 仍餘 ~2.6 GiB）** |
| **整卡功耗（`250 W` PL）** | `250 W` | `249 W` | `238–246 W` | `244 W` | **`249.5 W`**（`1,665 MHz`） | **250 W 內** |

> **備註：** 原版 `0.1.62` 於 Python 測試受各輪 MTP 接受率波動影響（`160.0–179.0 tok/s`），`R1–R3`（`159.7–160.5`）與 `R4`（`173.4–175.2`）顯著收斂區間，最終 `R5` 達 `181.1–185.4 tok/s`。`<think>` 貪婪推理於約 238 tokens（`1,077.5 ms`）自然觸發 EOS 結束。

---

## 3. 自研 `sm_80` CUDA 與 Tensor Core 核心深入解析（R1–R5）

| 階段 | 環境變數與補丁 | 核心微架構設計 | 實測收益與數值精度 |
|---|---|---|---|
| **R5** | `STRATA_SM80_GR_MMA=3`<br>（[`sm80-r1-r5-fused-gr.diff`](patches/sm80-r1-r5-fused-gr.diff)） | 三核心 `HC6` Hyper-Connections 管線（`sm80_gr_norm_bf16` + `sm80_gr_down_mma_v2` + `sm80_gr_up_mma`），採用 **`bf16 mma.sync.aligned.m16n8k16`**。將 FP32 激活一次性精確拆分為 `xs_hi + xs_lo` 存入 GA100 高速 40 MB L2 快取，權重以 `uint4` 直入 `mma` 免 shuffle，使 `T=1..8` 驗證視窗成本幾乎與 `T=1` 相同（於 `T=1..8` 優先於 `GR_UP8=2`）。 | `T=4` **`-0.89 ms/視窗`**（`33.20 → 24.30 µs`），`T=6` **`-1.64 ms`**（`44.22 → 27.09 µs`），**`+13.3 tok/s`**，`gr_v3_screen` **`0 differing`**。 |
| **R5** | `STRATA_SM80_Q6_MMA=3` + `STRATA_Q6_PACKED=0`<br>（[`sm80-r5-native-mmvq-q6-mma.diff`](patches/sm80-r5-native-mmvq-q6-mma.diff)） | `sm80_q6_k_mma_v3_kernel`：單 warp 區塊以合併 32-bit 載入將 2 個 `Q6_K` 區塊（`420 B = 105 uint32_t`）暫存至 `smem`，再交由硬體 **`int8 mma.sync.aligned.m8n8k16`**（`K=16` 完美對齊 `Q6_K` 的 16 元素子塊縮放）。在 `native_mmvq_il` 內建自適應分派器，加速 `4096..10240` 稠密層（`1.20–1.50×`）及 `248,320 × 2,560` 輸出頭（`547 µs` 對比 `796–1,007 µs`，`1.46–1.78×`）。 | **`-0.50 ms/視窗`**（**`+7.4 tok/s`**），由 `STRATA_Q6_PACKED=1` 釋放 **`+497 MiB` VRAM**（較 R4 淨增 `+478 MiB`），**`max_abs/rms = 6.1e-7`**。 |
| **R5** | `--spec 5` + `STRATA_SPEC_COST=1` | 當 Hyper-Connections 與 `Q6_K` 轉由 `N=8` Tensor Core 處理後，驗證視窗由 `T=4` 擴展至 `T=5` 幾乎零邊際成本，全面拉升四類負載淨吞吐。 | **`+8 至 +23 tok/s`**（`c_code 201.7`、`ru_text 202.4`、`think_hi 220.9 tok/s`）。 |
| **R4** | `STRATA_SM80_GU_FAST=2`<br>（[`sm80-r1-r5-iq-kernels.diff`](patches/sm80-r1-r5-iq-kernels.diff)） | `sm80_gu_swiglu_iq3s_fast512_kernel<false>`：僅於 `smem` 快取 `iq3s_grid[512]`（`2 KB`，區塊開頭每執行緒載入 1 次，零內層 barrier），成對解碼 `gate` + `up` `IQ3_S` 權重，令 `xq` 激活讀取減半並消除每輪迴圈 80 次全域 `LDG`。 | **`-0.60 ms/視窗`**（`T=4`：`96.5 → 83.9 µs/層`），**100% 位元精確（bit-exact）**。 |
| **R2+R4** | `STRATA_SM80_DOWN_STAGED=2`<br>（[`sm80-r1-r5-iq-kernels.diff`](patches/sm80-r1-r5-iq-kernels.diff)） | `sm80_down_iq4nl_staged_ed_kernel`：16-byte `cp.async.ca.shared.global` 異步預取 32 行 `IQ4_NL`（`11,520 B`），並與 4 組 warp 並行 `ed_stage_entry<20, false>` 重疊，徹底消除 `48 B` 區域堆疊溢出（`13 STL + 3 LDL → 0`，**`REG: 63, STACK: 0`**）。 | **`-0.32 至 -0.36 ms/視窗`**（`+3..+7 tok/s`），**100% 位元精確**。 |
| **R3+R4** | `STRATA_SM80_GR_UP8=2`（配合原版 `STRATA_GR_V3_PF=133`）<br>（[`sm80-r1-r5-fused-gr.diff`](patches/sm80-r1-r5-fused-gr.diff)） | 每行 8 執行緒（`5` 組 hoisted `uint4`，100% warp 活躍率）配合 `__launch_bounds__(256, 3)` 消除 `40 B` 堆疊溢出（`REG: 80, STACK: 0`）；配合原版 `0.1.62` 單波 `RB=true` `gr_down_v3`（`T=2..3` 用 84 區塊、`T>=4` 用 44 區塊）。 | **`-0.75 至 -0.84 ms/視窗`**（`T=4`：`38.91 → 33.36 µs`），**100% 位元精確**。 |
| **R3+R4** | `STRATA_SM80_MMVF_AUX=1`<br>（[`sm80-r1-r5-native-bf16.diff`](patches/sm80-r1-r5-native-bf16.diff)） | `sm80_bf16_f32_mmvf_multi_aux_kernel<2..8>`：513 區塊 `STRATA_SMALL_UNR` 核心單次計算 512 行路由器 + 1 行共享專家門控（`REG: 32..42, STACK: 0`，`0 KB` smem）。 | **`-0.13 至 -0.65 ms/視窗`**（**每視窗減少 96–192 次核心啟動**），**100% 位元精確**。 |

與 R1–R5 並用的原版 `0.1.62` 解碼融合旗標：`STRATA_LFUSE=1`、`STRATA_QFUSE=1`、`STRATA_Q8_PACKED=1`、`STRATA_FUSE_DECODE=1`、`STRATA_VERIFY_QDEDUP=1`、`STRATA_GR_V3=1`、`STRATA_GR_V3_PF=133`、`STRATA_QSA_SPLIT_ATTN=1`，以及 `STRATA_EMBED_VRAM=1`（`322 MiB` 嵌入層常駐 HBM2e）。

---

## 4. 負面實驗結果 — 70-SM GA100 上哪些方案失敗及原因

在系統工程實踐中，記錄「為何看似合理卻在實測變慢的優化」與正向優化同等重要。以下所有方案均經過實作、Profiling 及嚴謹剔除：

| 遭淘汰方案 | 實測退化幅度 | GA100（70 SM、40 MB L2）底層成因 |
|---|---|---|
| **80 區塊核心（`gr_up_v3_q32_kernel`、`STRATA_HC_PERSIST=2`）** | **變慢 `+0.66 至 +0.85 ms/視窗`** | **70-SM 尾波量化（Tail Wave `70 + 10`）：** 在每 SM 1 區塊佔用率下，80 個區塊被迫拆成兩波，第 2 波時 **70 個 SM 中有 60 個完全閒置**（persistent 模式更要在 96 次全域 `grid_sync` 上反覆空等）。 |
| **重型 `smem` 權重預取（`STRATA_SM80_GU_STAGED=1/2/3`、`STRATA_SM80_GU_ED=1`）** | **變慢 `+0.05 至 +0.37 ms/視窗`** | **40 MB L2（`~5 TB/s`）勝過重型 `smem`：** 不同於精簡的 `IQ4_NL`（`11.5 KB`/區塊），32 行 gate + 32 行 up `IQ3_S` 重達 **`70.4 KB`/區塊**（`6.1×`）。經 `smem` 寫讀 `70.4 KB` 加上 512 執行緒兩次 `__syncthreads()`，開銷高於 GA100 直接 L1/L2 快取命中。 |
| **過度暫存器提升（`STRATA_SM80_GR_UP8=3`、`STRATA_GR_V3_PF=3`）** | **變慢 `+0.35 至 +0.51 ms/視窗`** | **突破 64 regs/thread 門檻：** 預載 `ppv[5][4]`（+20 regs）或於 `40 KB` 動態 `smem` 上預載 `wq[10]`（+40 regs）導致 SM 佔用率由 4 區塊驟降至 1–2 區塊。 |
| **內建 `int8` HC（`STRATA_HC_REQ8=1`、`STRATA_HC_Q8=1`）** | **變慢 `-10% 至 -18%`** | `fused_gr.cu` 中的 `dot8q` 以逐位元組純量方式將 `int8 → float` 解包並做 FMA，未用硬體 `dp4a`，ALU 週期反超直接讀 `BF16`。 |
| **內建 `STRATA_EXPDEC*` 與 `STRATA_SM80_MMVF_AUX=2`** | **變慢 `+0.32 ms`／`+0.7 至 +1.2 ms`** | `STRATA_GU_SWIGLU=1` 會繞過 `expdec_gu` 而 `expdec_d20` 仍逐 2 位元組讀取 `IQ4_NL`；`MMVF_AUX=2` 需 `40 KB` smem 且引入 1 ULP 誤差，明顯慢於零 smem 且位元精確的 `MMVF_AUX=1`。 |
| **`STRATA_GR_V3_QFUSE=1/2`、`STRATA_MMVF_ROWS`、`STRATA_SH_STREAM`、`STRATA_FUSE_HEAD_GR`** | **變慢 `+0.07 至 +0.46 ms/視窗`／破壞 logits** | `STRATA_QIL=1` 已要求交錯佈局 `xil_`，`gr_q8_tail` 的 `__threadfence()` 與原子操作阻塞 `gr_up`，`STRATA_SH_STREAM=1` 新增 96 對事件爭搶 70 SM，`STRATA_FUSE_HEAD_GR=1` 在 CUDA 上破壞 logits。 |
| **`DFlash2` 草稿器（3 組設定）對比原生 `MTP Q2_0`** | **俄語與 `<think>` 慢 `-10% 至 -23.3%`** | 跨 3 組參數對測（`--spec 6 conf 0.35`、`native head`、`--spec 8 conf 0.70`），原生 `MTP Q2_0`（`cyrillic` 詞表，約 `1.00 ms/視窗`、`80–88.6%` 接受率）全面勝出（`RU: 152.7 vs 117.2–122.5`、`<think>: 155.2 vs 137.7–144.0`）。 |
| **`--kv k8v4` 與 `--ple-io mmap`** | **7K Prefill 慢 `-10.8%`／`-61.9%`** | 在 64 GiB HBM2e 運行 152K 時，無損 `--kv int8` 已餘 `6.24 GiB`（`6,387 MiB`）VRAM；而 `--ple-io mmap` 令 7K Prefill 暴跌 `2.6×`（`3,885 → 1,478.8 tok/s`），故維持 `direct` + `--ple-row-cache 8388608`。 |
| **可選投影向量（`experimental_speed_projection=1`）** | **啟用時程式碼 PPL 退化 `+15%`、MTP 吞吐降 `-9.2% 至 -15.3%`** | 預設關閉（`cvec=0`）可保持程式碼品質，將 MTP 接受率由 `64.3–71.7%` 升至 `75.7–80.9%` 並提速 `+10.1% 至 +18.1%`（`py_code 146.3 → 170.6`、`ru_text 138.1 → 163.1`、`<think> 144.3 → 165.3`、`decode_7k 148.1 → 163.1 tok/s`）。 |

---

## 5. 免重啟 HBM2e `NDIV=70` 調校與安全認證

1. 將 [`patches/cmpunlocker-hbm2e-plm.patch`](patches/cmpunlocker-hbm2e-plm.patch) 套用至 `cmpunlocker`（`open-gpu-kernel-modules 610.57.04`）的 `kernel_gsp.c`，於 `plmTable[]` 加入 `0x009a0168U`（`FBPA_MEM`）與 `0x009a3c7cU`（`FBPA_PLL`）。
2. 重編並熱重載 `nvidia.ko`（停止 GPU 行程後免重啟主機），使用 `fbpa_regs` 確認 PLM 解鎖成功。
3. 安裝 [`170tune`](https://github.com/cachenetics/170tune)，先備份原廠暫存器並對個別顯示卡進行嚴格壓力驗證後再持久化：

```bash
sudo 170tune preflight
sudo 170tune snapshot-stock
sudo 170tune mclk-gate 70 4      # 4/4 輪 61,376 MiB 全顯存 + 17,856 GEMM 位元精確檢測
sudo 170tune gate 200 1695 4
```

4. 參照 [`configs/170tune-persist.conf.example`](configs/170tune-persist.conf.example) 持久化設定（`NDIV=70`、`OFFSET=200`、`CLK=1695`）。

---

## 6. 快速重現與基準測試

1. 準備上游 [`Niko1221/Strata`](https://github.com/Niko1221/Strata)（`v0.2.16`），由 [`ISTA-DASLab`](https://huggingface.co/ISTA-DASLab) 下載 `IQ3_S` 分片與 `mmproj`，依上游文件產生 Strata pack 及 MTP runtime，再參照 [`patches/README.md`](patches/README.md) 套用 4 份 `sm_80` 補丁並以 CUDA 13.0 編譯（`-DCMAKE_CUDA_ARCHITECTURES=80`）。
2. 調整 [`configs/strata-iq3_s.json`](configs/strata-iq3_s.json) 路徑，於終端機 1 配合 [`configs/strata.service.example`](configs/strata.service.example)（先建立 `strata` 帳號、`/opt/strata/venv` 及 `/var/log/strata/`）或 `source configs/env-flags.sh` 啟動服務。
3. 於終端機 2 執行零外部依賴的標準測試腳本：

```bash
python3 benchmarks/bench_strata.py \
  --base-url http://127.0.0.1:5000 \
  --model qwen3.8-flash-next-iq3_s \
  --runs 2 \
  --with-prefill \
  --output my-cmp170hx-run.json
```

---

## 7. 倉庫結構

```text
cmp170hx-strata-iq3s-recipe/
├── README.md                              # 英文主指南
├── README.zh-HK.md                        # 繁體中文（香港）技術指南
├── README.ru.md                           # 俄文技術指南
├── CITATION.cff                           # 引用元數據
├── LICENSE                                # MIT 授權條款
├── configs/                               # strata-iq3_s.json、env-flags.sh、systemd 及 170tune 範本
├── patches/                               # 4 份 sm_80 (R1–R5) diff + cmpunlocker PLM 補丁 + README
├── benchmarks/                            # results.json 與 bench_strata.py
└── docs/                                  # 三語 GitHub Pages 展示頁（index.html、styles.css、app.js）
```

---

## 8. 上游專案鳴謝

本倉庫由 **Dmitrii Alekhin** 整理並發佈自研 `sm_80` R1–R5 CUDA／Tensor Core 核心補丁、HBM2e PLM 解鎖整合、系統化 A/B 與負面結果測試及生產設定。核心上游開源組件版權與貢獻歸屬各原作者：

- **Strata 推理引擎（`v0.2.16` / `0.1.62`）**：[`Niko1221/Strata`](https://github.com/Niko1221/Strata)（MIT 授權）
- **模型與量化**：Qwen 團隊與 [`ISTA-DASLab`](https://huggingface.co/ISTA-DASLab)（`Qwen3.8-Flash-Next-GSQ-RCO-GGUF`，`IQ3_S`）
- **CMP 170HX 驅動解鎖**：[`amoghmunikote/cmpunlocker`](https://github.com/amoghmunikote/cmpunlocker)（64 GiB BAR1 鳴謝 `asm64-hooligan`）
- **用戶態即時時脈與 HBM2e 認證工具**：[`cachenetics/170tune`](https://github.com/cachenetics/170tune)
- **CMP 170HX 社群**：[`cmp.wiki`](https://cmp.wiki/)

---

## 9. 作者與聯絡方式

**Dmitrii Alekhin**  
電郵：[DmitryAlekhinUS@gmail.com](mailto:DmitryAlekhinUS@gmail.com)  
授權條款：[MIT License](LICENSE)
