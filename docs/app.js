'use strict';

(() => {
  const SUPPORTED_LANGS = ['en', 'zh-HK', 'ru'];

  const TRANSLATIONS = {
    en: {
      pageTitle: 'Qwen3.8-Flash-Next IQ3_S on 1× NVIDIA CMP 170HX — Strata sm_80 Recipe',
      skip: 'Skip to main content',
      menuLabel: 'Sections',
      ariaPrimaryNav: 'Primary navigation',
      ariaSectionsBtn: 'Toggle section navigation',
      ariaLangSwitcher: 'Language switcher',
      ariaOutlineBtn: 'Table of contents',
      ariaOutlineNav: 'Outline',
      ariaBadges: 'Recipe metadata badges',
      ariaSidebar: 'Recipe summary',
      navQuick: 'Quick start',
      navHost: 'Host setup',
      navHostFull: 'One-time host setup',
      navBench: 'Headline numbers',
      navOther: 'Other measurements',
      navAbl: 'Ablations (MTP · cvec · KV · PLE)',
      navSettingsShort: 'Settings',
      navSettings: 'Settings, exactly',
      navFast: 'What makes it fast',
      navNegShort: 'What did not help',
      navNeg: 'Things that did not help',
      navDocs: 'Documentation & credits',
      switchLight: 'Switch to light theme',
      switchDark: 'Switch to dark theme',
      openGitHub: 'GitHub',
      tabRecipe: 'Recipe',
      tabBench: 'Benchmarks',
      tabLicense: 'MIT license',
      outlineTitle: 'Outline',
      heroTitle: 'Qwen3.8-Flash-Next IQ3_S on 1× NVIDIA CMP 170HX',
      byPrefix: 'by',
      leadStrong: 'Qwen3.8-Flash-Next (`IQ3_S`, 3.66 bpw, GSQ+RCO 2048-sample calibration) on a single 64 GiB NVIDIA CMP 170HX with a 155,648-token lossless `int8` KV cache, 100% resident routed MoE experts (24,576 / 24,576 — 0.0 MB PCIe/disk paging), optional native CUDA vision, and custom `sm_80` R1–R5 CUDA & Tensor Core kernels: 220.9 tok/s on high-effort `<think>` reasoning (+61.9% over 0.1.59.1), 201.7 tok/s on C systems code (210.9 tok/s at fixed T=4), 202.4 tok/s on Russian prose, 185.4 tok/s on Python, and 3,885 tok/s on 7K prefill — with 6,387 MiB (6.24 GiB) VRAM free at 249.5 W (250 W PL).',
      leadContext: 'This repository packages custom `sm_80` R1–R5 unified diffs, sanitized config templates, and benchmark scripts for serving Qwen3.8-Flash-Next `IQ3_S` on one unlocked 70-SM CMP 170HX with Strata v0.2.16 (engine 0.1.62), native MTP `Q2_0` speculative drafting (`--spec 5`, Cyrillic 24,576 draft vocab), and live HBM2e `NDIV=70` tuning (1,890 MHz, 4/4 mclk-gate sweeps, 0 ECC / 0 Xid). Every custom kernel in `patches/` is opt-in behind an explicit `STRATA_SM80_*` flag (default `0` = stock behavior).',
      whichSetupTitle: 'Which setups this recipe is for.',
      whichSetupBody: 'A single CMP 170HX exposing 64 GiB HBM2e on PCIe Gen2 ×16, even on an older Broadwell host (Xeon E5-2680 v4, 32 GiB DDR4 ECC, 256 GB NVMe). No second card, no P2P bridge, and no CPU expert offload: all 24,576 routed experts stay resident in HBM2e, leaving ~2.6 GiB headroom even alongside a 3.6 GiB co-resident GPU workload.',
      hQuick: 'Quick start',
      quickIntro: 'Clone upstream Strata `v0.2.16` and prepare your `IQ3_S` GGUF shards, Strata pack, and MTP runtime (see `patches/README.md`). Then run from this recipe repository root:',
      code1Label: '1. Apply sm_80 patches & build Strata v0.2.16 (CUDA 13.0)',
      code2Label: '2. Terminal 1 — Lock clocks, load R1–R5 flags & start server',
      code3Label: '3. Terminal 2 — Run reproducible benchmark suite',
      copyBtn: 'Copy',
      copySrBuild: 'build commands',
      copySrServe: 'server launch commands',
      copySrBench: 'benchmark command',
      copySrPlm: 'PLM patch',
      copySrTune: '170tune commands',
      copiedMsg: 'Copied',
      failedMsg: 'Copy failed',
      quoteHead: 'Note on projection & reasoning tokens:',
      quoteBody: 'Keep `experimental_speed_projection` disabled (`cvec=0`): enabling it regresses code perplexity by +15% and cuts MTP acceptance from 75.7–80.9% down to 64.3–71.7% (-9.2% to -15.3% tok/s; disabling gains +10.1% to +18.1%). For `<think>` reasoning calls, budget enough `max_tokens` for both the reasoning block and final answer.',
      hHost: 'One-time host setup',
      host1K: 'GPU:',
      host1V: 'One NVIDIA CMP 170HX unlocked to 64 GiB HBM2e (GA100, `sm_80`, 70 SM, PCIe 2.0 ×16). Power cap 250 W, SM clock locked 1,695 MHz with +200 MHz VF undervolt (sustained 1,665–1,680 MHz at 249.5 W).',
      host2K: 'Host CPU & RAM:',
      host2V: 'Intel Xeon E5-2680 v4 (14C/28T, governor `performance`), 32 GiB DDR4 ECC. Exporting `MALLOC_ARENA_MAX=2` drops steady host RSS from 22.8 GiB + 5.1 GiB swap to 7.9–8.1 GiB.',
      host3K: 'NVMe PLE storage:',
      host3V: '256 GB NVMe SSD using `--ple-io direct` and `--ple-row-cache 8388608` (3,885 tok/s 7K prefill — 2.6× faster than `--ple-io mmap`).',
      host4K: 'HBM2e NDIV=70 unlock:',
      host4V: 'Expose `FBPA_MEM` (`0x009a0168U`) and `FBPA_PLL` (`0x009a3c7cU`) in `cmpunlocker` `kernel_gsp.c`, reload `nvidia.ko` live, and qualify your silicon with `170tune` before persisting (+157.1 GB/s, 1,700.8 → 1,857.9 GB/s, 0 ECC / 0 Xid).',
      hbmDetailsSum: 'Show cmpunlocker PLM patch & 170tune NDIV=70 qualification commands',
      hbmCmdTitle: '170tune qualification & persist',
      hBench: 'Headline numbers',
      benchMethod1: 'Measured 2026-11-21 on 1× CMP 170HX (70 SMs, 64 GiB HBM2e, PCIe 2.0 ×16, 250 W PL, Xeon E5-2680 v4 host), warm greedy decoding (`temperature=0.0`, 256-token budget), 155,648-token lossless `int8` KV cache. All rates are in tok/s; bold marks the best figure per row. Raw dataset:',
      tableCaption: '5-stage optimization progression from Baseline 0.1.59.1 to R5 Tensor Cores + --spec 5',
      thMetric: 'Workload / metric',
      thBase: '0.1.59.1',
      thStock: 'Stock 0.1.62',
      thR13: 'R1–R3',
      thR4: 'R4 + NDIV=70',
      thR5: 'R5 TC (--spec 5)',
      thGain: 'Gain',
      benchFootnote: 'Ranges show min–max across warm consecutive runs: Stock 0.1.62 Python spanned `160.0–179.0` due to run-to-run MTP acceptance variance, while R1–R3 settled at `159.7–160.5` and R4 tightened to `173.4–175.2`. On C systems code, fixed `T=4` verification reaches `210.9 tok/s` and dynamic `--spec 5` reaches `201.7 tok/s`. On `<think>`, greedy generation stopped at natural EOS (~238 tokens in `1,077.5 ms`).',
      hOther: 'Other measurements',
      otherCaption: 'Other verified system and ablation measurements',
      thOtherKey: 'Other measurements',
      thOtherVal: 'Value',
      hAblations: 'Ablations: drafter, projection vector, KV cache & PLE I/O',
      ablIntro: 'Every production choice was A/B tested on the same card at 152K `int8` KV and 100% resident experts:',
      abl1Title: 'Drafter A/B — Native MTP Q2_0 vs 3 tuned DFlash2 configs (identical control cvec=1, tok/s):',
      drafterCaption: 'Native MTP Q2_0 vs DFlash2 throughput in tok/s',
      thDrafter: 'Drafter configuration',
      thColC: 'C code',
      thColPy: 'Python',
      thColRu: 'RU prose',
      thColThink: '<think>',
      thPrefill7k: '7K prefill',
      thDecode7k: '7K decode',
      abl2Title: 'Projection vector (experimental_speed_projection, tok/s):',
      cvecCaption: 'experimental_speed_projection ON vs OFF',
      thSuite: 'Suite',
      thCvecOn: 'cvec=1 (ON)',
      thCvecOff: 'cvec=0 (OFF)',
      thDelta: 'Gain (OFF)',
      abl3Title: 'KV precision & PLE storage I/O (152K ctx, 7K prefill):',
      memioCaption: 'KV cache and PLE I/O comparison',
      thSetting: 'Option',
      thNotes: 'Notes / VRAM',
      hSettings: 'Settings, exactly',
      settingsLead: 'Full production flags live in `configs/env-flags.sh` and `configs/strata-iq3_s.json`. Upstream `0.1.62` decode fusions enabled alongside R1–R5: `STRATA_LFUSE=1`, `STRATA_QFUSE=1`, `STRATA_Q8_PACKED=1`, `STRATA_FUSE_DECODE=1`, `STRATA_VERIFY_QDEDUP=1`, `STRATA_GR_V3=1`, `STRATA_GR_V3_PF=133`, `STRATA_QSA_SPLIT_ATTN=1`, `STRATA_EMBED_VRAM=1` (322 MiB).',
      settingsCaption: 'Production sm_80 environment flags and measured impact',
      thFlag: 'Setting / flag',
      thDefault: 'Production value',
      thDesc: 'Description & measured impact',
      hFast: 'What makes it fast',
      fastIntro: 'On a 70-SM GA100 behind PCIe 2.0 ×16, sparse MoE decoding is bounded simultaneously by HBM2e bandwidth, CUDA graph launch overhead, and 70-SM wave quantization. Six targeted changes account for the +61.9% jump over 0.1.59.1:',
      hNeg: 'Things that did not help, so you need not try them',
      negIntro: 'Every optimization below was implemented, profiled on 70-SM GA100 (40 MB L2), and removed because it regressed real decode, prefill, or logit parity:',
      negCaption: 'Rejected optimizations and root causes on 70-SM GA100',
      thRejected: 'Rejected optimization',
      thRegress: 'Measured regression',
      thCause: 'Root cause on 70-SM GA100',
      hDocs: 'Documentation',
      doc1: 'trilingual full recipe guides',
      doc2: '4 unified sm_80 R1–R5 kernel diffs + cmpunlocker HBM2e PLM patch',
      doc3: 'raw JSON telemetry and zero-dependency reproducible benchmark script',
      doc4: 'env-flags.sh, strata-iq3_s.json, strata.service.example, and 170tune-persist.conf.example',
      hCredits: 'Licences & credits',
      creditsBody: 'Custom `sm_80` R1–R5 patches, HBM2e PLM integration, benchmarks, and configs are MIT-licensed (© 2026 Dmitrii Alekhin,',
      creditsSuffix: '). Built on top of foundational upstream projects:',
      cred1: '(Niko1221, MIT)',
      cred5: 'CMP 170HX community',
      sideAbout: 'About',
      sideDesc: 'Single-GPU CMP 170HX (64 GiB HBM2e, sm_80) + Strata v0.2.16 + Qwen3.8-Flash-Next IQ3_S recipe: custom R1–R5 CUDA & Tensor Core kernels, live NDIV=70 HBM2e unlock (1,857.9 GB/s), and 220.9 tok/s verified benchmarks.',
      sideMeta1: 'MIT license',
      sideMeta2: 'Verified 2026-11-21 · 0 ECC/Xid',
      sideMeta3: '1× 64 GiB · 70 SM · 250 W PL',
      sideQuick: 'Quick telemetry',
      skPeak: 'Peak <think>',
      skSuites: 'C / RU / Py',
      skPrefill: '7K Prefill',
      skVram: 'Free VRAM',
      skPower: 'Power (250 W PL)',
      sideFiles: 'Repository files',
      tableRows: [
        ['1 user · C code (256 tok)', '131.9', '167.5–176.6', '176.9–177.0', '189.3–189.4', '201.1–201.7', '+52.9%'],
        ['1 user · Python (256 tok)', '134.9', '160.0–179.0', '159.7–160.5', '173.4–175.2', '181.1–185.4', '+37.4%'],
        ['1 user · Russian prose (256 tok)', '118.8', '162.6–163.1', '163.2–164.9', '178.8–178.9', '193.2–202.4', '+70.4%'],
        ['1 user · Reasoning <think> (high)', '136.4', '165.3', '187.4', '198.2', '220.9', '+61.9%'],
        ['HBM2e bandwidth (mem_probe)', '1,700.8 GB/s', '1,700.8 GB/s', '1,700.8 GB/s', '1,857.9 GB/s', '1,857.9 GB/s', '+9.24%'],
        ['Resident MoE experts', '91.4% (22,472)', '100% (24,576)', '100% (24,576)', '100% (24,576)', '100% (0.0 MB paging)', 'Zero stalls'],
        ['Free VRAM (steady-state)', '6,481 MiB', '6,211–6,377 MiB', '5,659–5,883 MiB', '5,909 MiB', '6,387 MiB', '+478 MiB vs R4'],
        ['Board power (250 W PL)', '250 W', '249 W', '238–246 W', '244 W', '249.5 W', 'Within 250 W PL']
      ],
      otherRows: [
        ['C systems code (fixed T=4)', '210.9 tok/s (201.7 tok/s with dynamic --spec 5)'],
        ['7K prefill (int8 KV + direct PLE)', '3,885 tok/s vs 3,467 tok/s (--kv k8v4, -10.8%) and 1,478.8 tok/s (--ple-io mmap, -61.9%)'],
        ['HBM2e qualification (NDIV=70)', '1,857.9 GB/s @ 1,890 MHz (243.05 ns vs 248.69 ns stock); 170tune mclk-gate 70 4: 4/4 sweeps (61,376 MiB) + 17,856 GEMM, 0 ECC / 0 Xid'],
        ['VRAM headroom & co-residency', '6,387 MiB (6.24 GiB) free steady-state (Q6_PACKED=0 reclaimed +497 MiB, net +478 MiB vs R4); ~2.6 GiB free over a 3.6 GiB co-resident workload'],
        ['Host RAM footprint', '7.9–8.1 GiB RSS via MALLOC_ARENA_MAX=2 (down from 22.8 GiB RSS + 5.1 GiB swap)'],
        ['Multimodal vision (optional)', 'Native CUDA strata-vision + BF16 mmproj: 1,351 MiB VRAM, 2.3 s startup'],
        ['Verify window latency', '12.39 ms/window on high-effort <think> (220.9 tok/s, ~238 tokens in 1,077.5 ms)']
      ],
      drafterRows: [
        ['Native MTP Q2_0 (--spec 4, cyrillic 24,576)', '173.5', '156.8', '152.7', '155.2', '3,804', '153.9'],
        ['DFlash2 (--spec 6, conf 0.35)', '162.8', '148.8', '122.5', '144.0', '3,728', '147.1'],
        ['DFlash2 (native head)', '156.1', '153.9', '117.2', '137.7', '—', '146.3'],
        ['DFlash2 (--spec 8, conf 0.70)', '167.7', '149.5', '120.8', '140.8', '—', '147.8']
      ],
      cvecRows: [
        ['Python (py_code)', '146.3', '170.6', '+16.6%'],
        ['Russian (ru_text)', '138.1', '163.1', '+18.1%'],
        ['Reasoning <think>', '144.3', '165.3', '+14.6%'],
        ['7K decode', '148.1', '163.1', '+10.1%']
      ],
      memioRows: [
        ['--kv int8 (default)', '3,885 tok/s', 'Lossless @ 155,648 ctx; 6,339 MiB free; 155.2 <think>'],
        ['--kv k8v4', '3,467 tok/s', '-10.8% prefill; 7,039 MiB free; 149.7 <think>'],
        ['--ple-io direct (default)', '3,885 tok/s', 'With --ple-row-cache 8388608; 2.6× faster than mmap'],
        ['--ple-io mmap', '1,478.8 tok/s', '-61.9% 7K prefill collapse']
      ],
      settingsRows: [
        ['STRATA_SM80_GR_MMA', '3', 'R5 3-kernel HC6 bf16 mma.sync.aligned.m16n8k16 (-0.89 ms @ T=4, -1.64 ms @ T=6, +13.3 tok/s, 0 differing; takes precedence over GR_UP8=2 for T=1..8)'],
        ['STRATA_SM80_Q6_MMA + Q6_PACKED', '3 / 0', 'R5 int8 mma.m8n8k16 Q6_K output head (1.46–1.78× faster, -0.50 ms, +7.4 tok/s, reclaims +497 MiB VRAM, 6.1e-7 RMS)'],
        ['STRATA_SM80_GU_FAST', '2', 'R4 paired IQ3_S gate+up with 2 KB smem grid only (-0.60 ms/window, 96.5 → 83.9 µs/layer @ T=4, bit-exact)'],
        ['STRATA_SM80_DOWN_STAGED', '2', 'R2/R4 16B cp.async IQ4_NL staging + zero stack spill (REG:63 STACK:0, -0.32..-0.36 ms/window, bit-exact)'],
        ['STRATA_SM80_GR_UP8 + GR_V3_PF', '2 / 133', 'R3/R4 8t/row zero-spill gr_up (REG:80) paired with upstream 0.1.62 70-SM 1-wave gr_down_v3 (-0.75..-0.84 ms/window, bit-exact)'],
        ['STRATA_SM80_MMVF_AUX', '1', 'R3/R4 513-block fused router + shared-expert gate for NT=2..8 (-0.13..-0.65 ms, -96..-192 launches/window)'],
        ['--spec / --kv / --ple-io', '5 / int8 / direct', 'Native MTP Q2_0 (cyrillic 24,576 vocab, STRATA_SPEC_COST=1), 155,648 lossless int8 KV, direct NVMe PLE']
      ],
      fastItems: [
        ['R5 Tensor Core Hyper-Connections (STRATA_SM80_GR_MMA=3):', 'Splits FP32 activations into exact 2-component xs_hi + xs_lo once into GA100’s 40 MB L2 and runs bf16 mma.sync.aligned.m16n8k16 without shuffles, cutting -0.89 ms @ T=4 and -1.64 ms @ T=6 (+13.3 tok/s, 0 differing).'],
        ['R5 int8 Tensor Core Q6_K output head (STRATA_SM80_Q6_MMA=3, Q6_PACKED=0):', 'Coalesced 32-bit staging of 2 Q6_K blocks (420 B) per warp + int8 mma.m8n8k16 (K=16 matches Q6_K sub-blocks) speeds up the 248,320 × 2,560 lm_head 1.46–1.78× (-0.50 ms, +7.4 tok/s) and reclaims +497 MiB VRAM (net +478 MiB vs R4).'],
        ['Paired IQ3_S gate/up & cp.async IQ4_NL down (GU_FAST=2, DOWN_STAGED=2):', 'Caching only the 2 KB iq3s_grid in smem halves xq activation reads (-0.60 ms), while 16-byte cp.async.ca staging of IQ4_NL eliminates 48 B stack spill (-0.36 ms), both 100% bit-exact.'],
        ['70-SM wave-aligned grids & launch fusion (GR_UP8=2, GR_V3_PF=133, MMVF_AUX=1):', 'Eliminates 70+10 tail waves and merges 512 router rows + 1 shared-expert gate into a single 513-block launch (-96 to -192 graph launches/window).'],
        ['Live HBM2e NDIV=70 tuning (+9.24% bandwidth):', 'Opening FBPA PLM masks in cmpunlocker lets 170tune run qualified 1,890 MHz HBM2e (1,857.9 GB/s vs 1,700.8 GB/s stock, 0 ECC/Xid), directly lifting memory-bound MoE decode.'],
        ['Native MTP Q2_0 + --spec 5 + cvec=0:', 'Once HC6 and Q6_K run on N=8 Tensor Cores, stepping from T=4 to T=5 verify tokens is nearly free (+8 to +23 tok/s), while disabling experimental_speed_projection lifts acceptance to 75.7–88.6%.']
      ],
      negRows: [
        ['80-block kernels (gr_up_v3_q32, STRATA_HC_PERSIST=2)', '+0.66 to +0.85 ms/window', '70-SM tail-wave quantization: 80 blocks at 1 blk/SM split into 70 + 10, leaving 60 SMs idle in wave 2 (plus 96 global grid_sync barriers).'],
        ['Heavy smem IQ3_S staging (GU_STAGED=1..3, GU_ED=1)', '+0.05 to +0.37 ms/window', '32 gate + 32 up IQ3_S rows take 70.4 KB/blk (6.1× IQ4_NL); staging through smem + 2× __syncthreads() loses to GA100’s 40 MB L2 (~5 TB/s).'],
        ['Aggressive register hoisting (GR_UP8=3, GR_V3_PF=3)', '+0.35 to +0.51 ms/window', 'Exceeding 64 regs/thread (+20..+40 hoisted regs) collapses SM occupancy from 4 down to 1–2 blocks/SM.'],
        ['Scalar int8 HC (HC_REQ8=1), EXPDEC, SH_STREAM, FUSE_HEAD_GR', '-10% to -18% / +0.22..+1.2 ms', 'dot8q unpacks int8→float without hardware dp4a; EXPDEC/MMVF_AUX=2 add +0.32..+1.2 ms; SH_STREAM adds 96 contending CUDA events; FUSE_HEAD_GR corrupts logits on CUDA.'],
        ['Tuned DFlash2 (3 configs) vs Native MTP Q2_0', '-10% to -23.3% on RU & <think>', 'Native MTP Q2_0 with Cyrillic vocab (80–88.6% acceptance, ~1.0 ms/window) beat all 3 DFlash2 configs across every suite.'],
        ['--kv k8v4, --ple-io mmap, experimental_speed_projection=1', '-10.8% / -61.9% prefill · +15% PPL', 'Lossless int8 KV fits with 6.24 GiB free; direct PLE beats mmap 2.6×; disabling cvec gains +10.1% to +18.1% MTP throughput.']
      ]
    },

    'zh-HK': {
      pageTitle: 'Qwen3.8-Flash-Next IQ3_S 單卡 NVIDIA CMP 170HX — Strata sm_80 配方',
      skip: '跳至主要內容',
      menuLabel: '章節',
      ariaPrimaryNav: '主導覽',
      ariaSectionsBtn: '切換章節選單',
      ariaLangSwitcher: '語言切換',
      ariaOutlineBtn: '目錄',
      ariaOutlineNav: '頁面大綱',
      ariaBadges: '配方標籤',
      ariaSidebar: '配方摘要',
      navQuick: '快速開始',
      navHost: '主機設定',
      navHostFull: '一次性主機設定',
      navBench: '核心實測數據',
      navOther: '其他實測',
      navAbl: '消融實驗 (MTP · cvec · KV · PLE)',
      navSettingsShort: '參數',
      navSettings: '完整參數設定',
      navFast: '加速關鍵',
      navNegShort: '無效方案',
      navNeg: '已驗證無效方案',
      navDocs: '文件與鳴謝',
      switchLight: '切換至淺色主題',
      switchDark: '切換至深色主題',
      openGitHub: 'GitHub',
      tabRecipe: '配方',
      tabBench: '基準測試',
      tabLicense: 'MIT 授權',
      outlineTitle: '目錄',
      heroTitle: 'Qwen3.8-Flash-Next IQ3_S 單卡 NVIDIA CMP 170HX',
      byPrefix: '作者',
      leadStrong: '於單張 64 GiB NVIDIA CMP 170HX 運行 Qwen3.8-Flash-Next（`IQ3_S`，3.66 bpw，GSQ+RCO 2048 樣本校準），配置 155,648-token 無損 `int8` KV 快取、100% 路由專家常駐 VRAM（24,576 / 24,576，0.0 MB PCIe／磁碟換頁）、選用原生 CUDA 視覺與自研 `sm_80` R1–R5 CUDA／Tensor Core 核心：高強度 `<think>` 推理達 220.9 tok/s（較 0.1.59.1 +61.9%）、C 系統程式 201.7 tok/s（固定 T=4 達 210.9 tok/s）、俄語文本 202.4 tok/s、Python 185.4 tok/s、7K 預填充 3,885 tok/s，穩態仍餘 6,387 MiB（6.24 GiB）VRAM（249.5 W / 250 W PL）。',
      leadContext: '本倉庫整理單張解鎖 70-SM CMP 170HX 搭配 Strata v0.2.16（0.1.62 引擎）所需之自研 `sm_80` R1–R5 unified diff、去敏設定檔範本與基準測試腳本，整合原生 MTP `Q2_0` 投機解碼（`--spec 5`、cyrillic 24,576 詞表）與免重啟 HBM2e `NDIV=70` 解鎖（1,890 MHz，4/4 mclk-gate 通過，0 ECC / 0 Xid）。`patches/` 內每項核心修改均由 `STRATA_SM80_*` 環境變數控制（預設 `0` 為原版）。',
      whichSetupTitle: '適用硬件配置。',
      whichSetupBody: '單張解鎖 64 GiB HBM2e 的 PCIe Gen2 ×16 CMP 170HX，即便搭配舊款 Broadwell 主機（Xeon E5-2680 v4、32 GiB DDR4 ECC、256 GB NVMe）亦無需多卡、無需 P2P 或 CPU 專家卸載：全部 24,576 專家常駐 HBM2e，共駐 3.6 GiB 負載後仍餘 ~2.6 GiB 顯存。',
      hQuick: '快速開始',
      quickIntro: '請先取得上游 Strata `v0.2.16` 並準備 `IQ3_S` GGUF 分片、Strata pack 與 MTP runtime（詳見 `patches/README.md`），再於本配方倉庫根目錄執行：',
      code1Label: '1. 套用 sm_80 補丁並編譯 Strata v0.2.16（CUDA 13.0）',
      code2Label: '2. 終端機 1 — 鎖定時脈、載入 R1–R5 旗標並啟動服務',
      code3Label: '3. 終端機 2 — 執行可重現基準測試',
      copyBtn: '複製',
      copySrBuild: '編譯指令',
      copySrServe: '啟動服務指令',
      copySrBench: '基準測試指令',
      copySrPlm: 'PLM 補丁',
      copySrTune: '170tune 指令',
      copiedMsg: '已複製',
      failedMsg: '複製失敗',
      quoteHead: '投影向量與推理 Token 備註：',
      quoteBody: '請維持關閉 `experimental_speed_projection`（`cvec=0`）：開啟會令程式碼 PPL 退化 +15%，並將 MTP 接受率由 75.7–80.9% 拉低至 64.3–71.7%（吞吐下降 -9.2% 至 -15.3%；關閉可獲 +10.1% 至 +18.1% 增益）。呼叫 `<think>` 推理時請預留足夠 `max_tokens`。',
      hHost: '一次性主機設定',
      host1K: 'GPU：',
      host1V: '單張解鎖 64 GiB HBM2e 的 NVIDIA CMP 170HX（GA100，`sm_80`，70 SM，PCIe 2.0 ×16）。功耗牆 250 W，鎖頻 1,695 MHz 配 +200 MHz VF 降壓（持續 1,665–1,680 MHz，249.5 W）。',
      host2K: '主機 CPU 與記憶體：',
      host2V: 'Intel Xeon E5-2680 v4（14C/28T，`performance`），32 GiB DDR4 ECC。設定 `MALLOC_ARENA_MAX=2` 可將主機 RSS 由 22.8 GiB + 5.1 GiB swap 壓低至 7.9–8.1 GiB。',
      host3K: 'NVMe PLE 儲存：',
      host3V: '256 GB NVMe SSD 使用 `--ple-io direct` 與 `--ple-row-cache 8388608`（7K 預填充 3,885 tok/s，較 `--ple-io mmap` 快 2.6×）。',
      host4K: 'HBM2e NDIV=70 解鎖：',
      host4V: '於 `cmpunlocker` 的 `kernel_gsp.c` 開放 `FBPA_MEM`（`0x009a0168U`）與 `FBPA_PLL`（`0x009a3c7cU`），免重啟重載 `nvidia.ko`，並以 `170tune` 認證後持久化（+157.1 GB/s，1,700.8 → 1,857.9 GB/s，0 ECC / 0 Xid）。',
      hbmDetailsSum: '展開 cmpunlocker PLM 補丁與 170tune NDIV=70 認證指令',
      hbmCmdTitle: '170tune 壓力認證與持久化',
      hBench: '核心實測數據',
      benchMethod1: '2026-11-21 於單張 CMP 170HX（70 SM、64 GiB HBM2e、PCIe 2.0 ×16、250 W PL、Xeon E5-2680 v4 主機）熱機貪婪解碼（`temperature=0.0`、上限 256 tokens、155,648 無損 `int8` KV）實測。所有吞吐單位為 tok/s，粗體標示各列最佳值。原始數據：',
      tableCaption: '五階段優化進程表（0.1.59.1 至 R5 Tensor Cores + --spec 5）',
      thMetric: '測試負載 / 指標',
      thBase: '0.1.59.1',
      thStock: '原版 0.1.62',
      thR13: 'R1–R3',
      thR4: 'R4 + NDIV=70',
      thR5: 'R5 TC (--spec 5)',
      thGain: '增幅',
      benchFootnote: '區間代表連續熱機多輪最小–最大值：原版 0.1.62 Python 因各輪 MTP 接受率波動跨度達 `160.0–179.0`，R1–R3 收斂至 `159.7–160.5`，R4 為 `173.4–175.2`。C 系統程式於固定 `T=4` 達 `210.9 tok/s`，動態 `--spec 5` 達 `201.7 tok/s`。`<think>` 測試於約 238 tokens（`1,077.5 ms`）自然觸發 EOS。',
      hOther: '其他實測',
      otherCaption: '其他已驗證系統與消融數據',
      thOtherKey: '其他實測項目',
      thOtherVal: '數值',
      hAblations: '消融實驗：草稿器、投影向量、KV 快取與 PLE I/O',
      ablIntro: '每項生產設定均於同卡 152K `int8` KV 與 100% 專家常駐條件下完成 A/B 對測：',
      abl1Title: '草稿器 A/B — 原生 MTP Q2_0 對比 3 組調優 DFlash2（同控 cvec=1，tok/s）：',
      drafterCaption: '原生 MTP Q2_0 與 DFlash2 吞吐對比（tok/s）',
      thDrafter: '草稿器設定',
      thColC: 'C 程式',
      thColPy: 'Python',
      thColRu: '俄語',
      thColThink: '<think>',
      thPrefill7k: '7K 預填充',
      thDecode7k: '7K 解碼',
      abl2Title: '投影向量（experimental_speed_projection，tok/s）：',
      cvecCaption: 'experimental_speed_projection 開啟對比關閉',
      thSuite: '測試集',
      thCvecOn: 'cvec=1（開）',
      thCvecOff: 'cvec=0（關）',
      thDelta: '關閉增幅',
      abl3Title: 'KV 精度與 PLE 儲存 I/O（152K 上下文、7K 預填充）：',
      memioCaption: 'KV 快取與 PLE I/O 對比',
      thSetting: '選項',
      thNotes: '備註 / 顯存',
      hSettings: '完整參數設定',
      settingsLead: '完整生產旗標見 `configs/env-flags.sh` 與 `configs/strata-iq3_s.json`。與 R1–R5 並用的原版 `0.1.62` 融合旗標：`STRATA_LFUSE=1`、`STRATA_QFUSE=1`、`STRATA_Q8_PACKED=1`、`STRATA_FUSE_DECODE=1`、`STRATA_VERIFY_QDEDUP=1`、`STRATA_GR_V3=1`、`STRATA_GR_V3_PF=133`、`STRATA_QSA_SPLIT_ATTN=1`、`STRATA_EMBED_VRAM=1`（322 MiB）。',
      settingsCaption: '生產環境 sm_80 旗標與實測效益',
      thFlag: '參數 / 旗標',
      thDefault: '生產設定值',
      thDesc: '說明與實測效益',
      hFast: '加速關鍵',
      fastIntro: '在 PCIe 2.0 ×16 的 70-SM GA100 上，稀疏 MoE 解碼同時受限於 HBM2e 頻寬、CUDA Graph 啟動延遲與 70-SM 尾波量化。以下六項改進帶來較 0.1.59.1 +61.9% 的躍升：',
      hNeg: '已驗證無效項目（不必重複踩坑）',
      negIntro: '以下每項方案均在 70-SM GA100（40 MB L2）實作並 Profiling，最終因拉慢真實解碼、預填充或破壞數值精確度而正式剔除：',
      negCaption: '70-SM GA100 上已剔除之優化與歸因',
      thRejected: '已剔除方案',
      thRegress: '實測退化',
      thCause: '70-SM GA100 根因',
      hDocs: '文件與檔案',
      doc1: '三語完整配方指南',
      doc2: '4 份 sm_80 R1–R5 核心 diff + cmpunlocker HBM2e PLM 補丁',
      doc3: '原始 JSON 遙測數據與零依賴可重現基準腳本',
      doc4: 'env-flags.sh、strata-iq3_s.json、strata.service.example 與 170tune-persist.conf.example',
      hCredits: '授權條款與鳴謝',
      creditsBody: '自研 `sm_80` R1–R5 補丁、HBM2e PLM 整合、基準測試與設定檔以 MIT 授權發佈（© 2026 Dmitrii Alekhin，',
      creditsSuffix: '），建基於以下開源專案：',
      cred1: '（Niko1221，MIT）',
      cred5: 'CMP 170HX 社群',
      sideAbout: '關於專案',
      sideDesc: '單卡 CMP 170HX（64 GiB HBM2e, sm_80）+ Strata v0.2.16 + Qwen3.8-Flash-Next IQ3_S 配方：自研 R1–R5 CUDA／Tensor Core 核心、免重啟 NDIV=70 HBM2e 解鎖（1,857.9 GB/s）及 220.9 tok/s 實測。',
      sideMeta1: 'MIT 授權',
      sideMeta2: '2026-11-21 驗證 · 0 ECC/Xid',
      sideMeta3: '1× 64 GiB · 70 SM · 250 W PL',
      sideQuick: '核心指標',
      skPeak: '最高 <think>',
      skSuites: 'C / 俄 / Py',
      skPrefill: '7K 預填充',
      skVram: '剩餘 VRAM',
      skPower: '功耗 (250 W PL)',
      sideFiles: '倉庫檔案',
      tableRows: [
        ['單一使用者 · C 系統程式 (256 tok)', '131.9', '167.5–176.6', '176.9–177.0', '189.3–189.4', '201.1–201.7', '+52.9%'],
        ['單一使用者 · Python (256 tok)', '134.9', '160.0–179.0', '159.7–160.5', '173.4–175.2', '181.1–185.4', '+37.4%'],
        ['單一使用者 · 俄語文本 (256 tok)', '118.8', '162.6–163.1', '163.2–164.9', '178.8–178.9', '193.2–202.4', '+70.4%'],
        ['單一使用者 · 高強度 <think>', '136.4', '165.3', '187.4', '198.2', '220.9', '+61.9%'],
        ['HBM2e 實測頻寬 (mem_probe)', '1,700.8 GB/s', '1,700.8 GB/s', '1,700.8 GB/s', '1,857.9 GB/s', '1,857.9 GB/s', '+9.24%'],
        ['VRAM 常駐專家', '91.4% (22,472)', '100% (24,576)', '100% (24,576)', '100% (24,576)', '100% (0.0 MB 分頁)', '零阻塞'],
        ['穩態剩餘 VRAM', '6,481 MiB', '6,211–6,377 MiB', '5,659–5,883 MiB', '5,909 MiB', '6,387 MiB', '較 R4 +478 MiB'],
        ['整卡功耗 (250 W PL)', '250 W', '249 W', '238–246 W', '244 W', '249.5 W', '250 W 內']
      ],
      otherRows: [
        ['C 系統程式（固定 T=4）', '210.9 tok/s（動態 --spec 5 為 201.7 tok/s）'],
        ['7K 預填充（int8 KV + direct PLE）', '3,885 tok/s 對比 3,467 tok/s（--kv k8v4，-10.8%）及 1,478.8 tok/s（--ple-io mmap，-61.9%）'],
        ['HBM2e 認證（NDIV=70）', '1,857.9 GB/s @ 1,890 MHz（延遲 243.05 ns 對 248.69 ns）；170tune mclk-gate 70 4：4/4 輪 61,376 MiB + 17,856 GEMM，0 ECC / 0 Xid'],
        ['顯存安全餘量', '穩態剩餘 6,387 MiB（6.24 GiB；Q6_PACKED=0 釋放 +497 MiB，較 R4 淨增 +478 MiB）；共駐 3.6 GiB 負載後仍餘 ~2.6 GiB'],
        ['主機記憶體佔用', 'MALLOC_ARENA_MAX=2 令 RSS 穩定於 7.9–8.1 GiB（原 22.8 GiB RSS + 5.1 GiB swap）'],
        ['多模態視覺（選用）', '原生 CUDA strata-vision + BF16 mmproj：1,351 MiB VRAM，2.3 秒啟動'],
        ['驗證視窗延遲', '高強度 <think> 單視窗 12.39 ms（220.9 tok/s，約 238 tokens 耗時 1,077.5 ms）']
      ],
      drafterRows: [
        ['原生 MTP Q2_0 (--spec 4, cyrillic 24,576)', '173.5', '156.8', '152.7', '155.2', '3,804', '153.9'],
        ['DFlash2 (--spec 6, conf 0.35)', '162.8', '148.8', '122.5', '144.0', '3,728', '147.1'],
        ['DFlash2 (native head)', '156.1', '153.9', '117.2', '137.7', '—', '146.3'],
        ['DFlash2 (--spec 8, conf 0.70)', '167.7', '149.5', '120.8', '140.8', '—', '147.8']
      ],
      cvecRows: [
        ['Python (py_code)', '146.3', '170.6', '+16.6%'],
        ['俄語文本 (ru_text)', '138.1', '163.1', '+18.1%'],
        ['高強度推理 <think>', '144.3', '165.3', '+14.6%'],
        ['7K 解碼', '148.1', '163.1', '+10.1%']
      ],
      memioRows: [
        ['--kv int8（預設）', '3,885 tok/s', '155,648 無損上下文；餘 6,339 MiB；155.2 <think>'],
        ['--kv k8v4', '3,467 tok/s', '預填充 -10.8%；餘 7,039 MiB；149.7 <think>'],
        ['--ple-io direct（預設）', '3,885 tok/s', '配 --ple-row-cache 8388608；較 mmap 快 2.6×'],
        ['--ple-io mmap', '1,478.8 tok/s', '7K 預填充暴跌 -61.9%']
      ],
      settingsRows: [
        ['STRATA_SM80_GR_MMA', '3', 'R5 三核心 HC6 bf16 mma.m16n8k16（T=4 省 -0.89 ms，T=6 省 -1.64 ms，+13.3 tok/s，0 differing；於 T=1..8 優先於 GR_UP8=2）'],
        ['STRATA_SM80_Q6_MMA + Q6_PACKED', '3 / 0', 'R5 int8 mma.m8n8k16 Q6_K 輸出頭（快 1.46–1.78×，-0.50 ms，+7.4 tok/s，釋放 +497 MiB VRAM，6.1e-7 RMS）'],
        ['STRATA_SM80_GU_FAST', '2', 'R4 成對 IQ3_S gate+up 僅快取 2 KB grid（-0.60 ms/視窗，T=4 96.5→83.9 µs/層，位元精確）'],
        ['STRATA_SM80_DOWN_STAGED', '2', 'R2/R4 16B cp.async IQ4_NL 零堆疊溢出（REG:63 STACK:0，-0.32..-0.36 ms/視窗，位元精確）'],
        ['STRATA_SM80_GR_UP8 + GR_V3_PF', '2 / 133', 'R3/R4 每行 8 執行緒無溢出 gr_up（REG:80）配合原版 0.1.62 單波 gr_down_v3（-0.75..-0.84 ms/視窗，位元精確）'],
        ['STRATA_SM80_MMVF_AUX', '1', 'R3/R4 513 區塊融合路由器 + 共享專家門控（NT=2..8，-0.13..-0.65 ms，-96..-192 次啟動）'],
        ['--spec / --kv / --ple-io', '5 / int8 / direct', '原生 MTP Q2_0（cyrillic 24,576，STRATA_SPEC_COST=1）、155,648 無損 int8 KV、direct NVMe PLE']
      ],
      fastItems: [
        ['R5 Tensor Core Hyper-Connections（STRATA_SM80_GR_MMA=3）：', '將 FP32 激活拆為精確 xs_hi + xs_lo 駐留 GA100 40 MB L2，以 bf16 mma.sync.aligned.m16n8k16 執行，T=4 省 -0.89 ms、T=6 省 -1.64 ms（+13.3 tok/s，0 differing）。'],
        ['R5 int8 Tensor Core Q6_K 輸出頭（STRATA_SM80_Q6_MMA=3, Q6_PACKED=0）：', '單 warp 合併 32-bit 暫存 2 個 Q6_K 區塊（420 B）配 int8 mma.m8n8k16（K=16 對齊子塊），令 248,320×2,560 輸出頭快 1.46–1.78×（-0.50 ms，+7.4 tok/s）並釋放 +497 MiB VRAM（較 R4 淨增 +478 MiB）。'],
        ['成對 IQ3_S gate/up 與 cp.async IQ4_NL down（GU_FAST=2, DOWN_STAGED=2）：', '僅在 smem 快取 2 KB iq3s_grid 令 xq 讀取減半（-0.60 ms），16-byte cp.async.ca 消除 48 B 堆疊溢出（-0.36 ms），均 100% 位元精確。'],
        ['70-SM 單波調度與圖融合（GR_UP8=2, GR_V3_PF=133, MMVF_AUX=1）：', '消除 70+10 尾波並將 512 路由器行 + 1 共享專家門控合為 513 區塊單次啟動（每視窗減 96–192 次啟動）。'],
        ['免重啟 HBM2e NDIV=70 調校（+9.24% 頻寬）：', '於 cmpunlocker 開放 FBPA PLM 後由 170tune 認證運行 1,890 MHz（1,857.9 GB/s 對 1,700.8 GB/s，0 ECC/Xid），直接推升頻寬受限的 MoE 解碼。'],
        ['原生 MTP Q2_0 + --spec 5 + cvec=0：', 'HC6 與 Q6_K 改走 N=8 Tensor Core 後，由 T=4 升至 T=5 近乎零額外延遲（+8 至 +23 tok/s），關閉 experimental_speed_projection 令接受率升至 75.7–88.6%。']
      ],
      negRows: [
        ['80 區塊核心（gr_up_v3_q32、STRATA_HC_PERSIST=2）', '+0.66 至 +0.85 ms/視窗', '70-SM 尾波量化：80 區塊拆成 70 + 10 兩波，第 2 波 60/70 SM 閒置（persistent 另加 96 次 grid_sync）。'],
        ['大型 smem IQ3_S 暫存（GU_STAGED=1..3、GU_ED=1）', '+0.05 至 +0.37 ms/視窗', '32 gate + 32 up IQ3_S 達 70.4 KB/區塊（IQ4_NL 的 6.1×），雙次 __syncthreads() 反輸 40 MB L2（~5 TB/s）。'],
        ['過度暫存器預載（GR_UP8=3、GR_V3_PF=3）', '+0.35 至 +0.51 ms/視窗', '超過 64 regs/執行緒令 SM 佔用率由 4 暴跌至 1–2 區塊/SM。'],
        ['純量 int8 HC（HC_REQ8=1）、EXPDEC、SH_STREAM、FUSE_HEAD_GR', '-10% 至 -18% / +0.22..+1.2 ms', 'dot8q 未用 dp4a；EXPDEC/MMVF_AUX=2 慢 +0.32..+1.2 ms；SH_STREAM 新增 96 對事件爭搶 70 SM；FUSE_HEAD_GR 破壞 logits。'],
        ['調優 DFlash2（3 組設定）對比原生 MTP Q2_0', '俄語與 <think> 慢 -10% 至 -23.3%', '原生 MTP Q2_0（cyrillic 詞表，80–88.6% 接受率，~1.0 ms/視窗）全面勝出全部 3 組 DFlash2。'],
        ['--kv k8v4、--ple-io mmap、experimental_speed_projection=1', '預填充 -10.8% / -61.9% · PPL +15%', '無損 int8 KV 已餘 6.24 GiB；direct PLE 較 mmap 快 2.6×；關閉 cvec 提速 +10.1% 至 +18.1%。']
      ]
    },

    ru: {
      pageTitle: 'Qwen3.8-Flash-Next IQ3_S на 1× NVIDIA CMP 170HX — Рецепт Strata sm_80',
      skip: 'Перейти к основному содержимому',
      menuLabel: 'Разделы',
      ariaPrimaryNav: 'Основная навигация',
      ariaSectionsBtn: 'Открыть меню разделов',
      ariaLangSwitcher: 'Переключатель языка',
      ariaOutlineBtn: 'Содержание',
      ariaOutlineNav: 'Содержание страницы',
      ariaBadges: 'Метки рецепта',
      ariaSidebar: 'Сводка рецепта',
      navQuick: 'Быстрый старт',
      navHost: 'Настройка хоста',
      navHostFull: 'Разовая настройка хоста',
      navBench: 'Основные замеры',
      navOther: 'Прочие замеры',
      navAbl: 'Абляции (MTP · cvec · KV · PLE)',
      navSettingsShort: 'Настройки',
      navSettings: 'Точные настройки',
      navFast: 'Почему это быстро',
      navNegShort: 'Что не помогло',
      navNeg: 'Что не помогло',
      navDocs: 'Документация и авторы',
      switchLight: 'Переключить на светлую тему',
      switchDark: 'Переключить на тёмную тему',
      openGitHub: 'GitHub',
      tabRecipe: 'Рецепт',
      tabBench: 'Бенчмарки',
      tabLicense: 'Лицензия MIT',
      outlineTitle: 'Содержание',
      heroTitle: 'Qwen3.8-Flash-Next IQ3_S на 1× NVIDIA CMP 170HX',
      byPrefix: 'автор',
      leadStrong: 'Qwen3.8-Flash-Next (`IQ3_S`, 3.66 bpw, калибровка GSQ+RCO на 2048 сэмплах) на одной 64 GiB NVIDIA CMP 170HX с lossless `int8` KV-кэшем на 155 648 токенов, 100% резидентных экспертов MoE (24 576 / 24 576 — 0.0 MB подкачки по PCIe/NVMe), опциональным нативным CUDA vision и кастомными ядрами `sm_80` R1–R5 (CUDA и Tensor Cores): 220.9 tok/s в режиме рассуждений `<think>` (+61.9% к 0.1.59.1), 201.7 tok/s на C-коде (210.9 tok/s при фиксированном T=4), 202.4 tok/s на русском тексте, 185.4 tok/s на Python и 3 885 tok/s на 7K-префилле — с запасом 6 387 MiB (6.24 GiB) свободной VRAM при 249.5 W (PL 250 W).',
      leadContext: 'Этот репозиторий собирает кастомные патчи `sm_80` R1–R5, очищенные шаблоны конфигов и скрипт бенчмарка для запуска Qwen3.8-Flash-Next `IQ3_S` на одной разблокированной 70-SM карте CMP 170HX на движке Strata v0.2.16 (0.1.62) с нативным драфтером MTP `Q2_0` (`--spec 5`, словарь cyrillic 24 576) и живым разгоном HBM2e `NDIV=70` (1 890 MHz, 4/4 прогона mclk-gate, 0 ECC / 0 Xid). Каждое ядро в `patches/` включается отдельным флагом `STRATA_SM80_*` (по умолчанию `0` = стоковое поведение).',
      whichSetupTitle: 'Для каких конфигураций этот рецепт.',
      whichSetupBody: 'Одна CMP 170HX с разблокированными 64 GiB HBM2e на шине PCIe Gen2 ×16 — даже на старом хосте Broadwell (Xeon E5-2680 v4, 32 GiB DDR4 ECC, 256 GB NVMe). Без второй карты, P2P-мостов и выгрузки экспертов в ОЗУ: все 24 576 экспертов постоянно живут в HBM2e, оставляя ~2.6 GiB запаса даже поверх соседней GPU-нагрузки на 3.6 GiB.',
      hQuick: 'Быстрый старт',
      quickIntro: 'Клонируйте апстрим Strata `v0.2.16` и подготовьте шарды `IQ3_S`, Strata-пак и MTP runtime (см. `patches/README.md`). Затем выполните из корня этого репозитория:',
      code1Label: '1. Патчи sm_80 и сборка Strata v0.2.16 (CUDA 13.0)',
      code2Label: '2. Терминал 1 — Фиксация частот, флаги R1–R5 и запуск сервера',
      code3Label: '3. Терминал 2 — Запуск воспроизводимого бенчмарка',
      copyBtn: 'Копировать',
      copySrBuild: 'команды сборки',
      copySrServe: 'команды запуска сервера',
      copySrBench: 'команду бенчмарка',
      copySrPlm: 'патч PLM',
      copySrTune: 'команды 170tune',
      copiedMsg: 'Скопировано',
      failedMsg: 'Ошибка',
      quoteHead: 'Замечание по проекции и токенам рассуждений:',
      quoteBody: 'Держите `experimental_speed_projection` выключенным (`cvec=0`): его включение ухудшает code PPL на +15% и роняет acceptance MTP с 75.7–80.9% до 64.3–71.7% (-9.2%…-15.3% tok/s; отключение даёт +10.1%…+18.1%). Для запросов с `<think>` закладывайте достаточный `max_tokens` на блок рассуждений и итоговый ответ.',
      hHost: 'Разовая настройка хоста',
      host1K: 'GPU:',
      host1V: 'Одна NVIDIA CMP 170HX с разблокированными 64 GiB HBM2e (GA100, `sm_80`, 70 SM, PCIe 2.0 ×16). Лимит 250 W, фиксация SM 1 695 MHz с андервольтом +200 MHz VF (эффективно 1 665–1 680 MHz при 249.5 W).',
      host2K: 'CPU и ОЗУ хоста:',
      host2V: 'Intel Xeon E5-2680 v4 (14C/28T, governor `performance`), 32 GiB DDR4 ECC. Экспорт `MALLOC_ARENA_MAX=2` снижает постоянный RSS хоста с 22.8 GiB + 5.1 GiB swap до 7.9–8.1 GiB.',
      host3K: 'NVMe для PLE:',
      host3V: '256 GB NVMe SSD с `--ple-io direct` и `--ple-row-cache 8388608` (3 885 tok/s в 7K-префилле — в 2.6× быстрее `--ple-io mmap`).',
      host4K: 'Разгон HBM2e NDIV=70:',
      host4V: 'Откройте маски `FBPA_MEM` (`0x009a0168U`) и `FBPA_PLL` (`0x009a3c7cU`) в `kernel_gsp.c` (`cmpunlocker`), перезагрузите `nvidia.ko` без ребута и проверьте карту через `170tune` перед фиксацией (+157.1 GB/s, 1 700.8 → 1 857.9 GB/s, 0 ECC / 0 Xid).',
      hbmDetailsSum: 'Показать патч cmpunlocker PLM и команды квалификации 170tune NDIV=70',
      hbmCmdTitle: 'Квалификация и фиксация 170tune',
      hBench: 'Основные замеры',
      benchMethod1: 'Замеры от 2026-11-21 на 1× CMP 170HX (70 SM, 64 GiB HBM2e, PCIe 2.0 ×16, PL 250 W, хост Xeon E5-2680 v4), тёплый жадный декод (`temperature=0.0`, лимит 256 токенов), lossless `int8` KV-кэш на 155 648 токенов. Все скорости в tok/s; жирным выделен лучший результат в строке. Сырые данные:',
      tableCaption: '5-этапная прогрессия оптимизаций от Baseline 0.1.59.1 до R5 Tensor Cores + --spec 5',
      thMetric: 'Нагрузка / метрика',
      thBase: '0.1.59.1',
      thStock: 'Сток 0.1.62',
      thR13: 'R1–R3',
      thR4: 'R4 + NDIV=70',
      thR5: 'R5 TC (--spec 5)',
      thGain: 'Прирост',
      benchFootnote: 'Диапазоны показывают min–max по последовательным тёплым прогонам: у Stock 0.1.62 в Python разброс был `160.0–179.0` из-за колебаний acceptance MTP, в R1–R3 стабилизировался на `159.7–160.5`, а в R4 сжался до `173.4–175.2`. В C-коде фиксированный `T=4` даёт `210.9 tok/s`, динамический `--spec 5` — `201.7 tok/s`. В `<think>` генерация завершилась по естественному EOS (~238 токенов за `1 077.5 мс`).',
      hOther: 'Прочие замеры',
      otherCaption: 'Прочие проверенные системные и абляционные замеры',
      thOtherKey: 'Параметр',
      thOtherVal: 'Результат',
      hAblations: 'Абляции: драфтер, проекционный вектор, KV-кэш и PLE I/O',
      ablIntro: 'Каждое продакшн-решение прошло A/B-проверку на той же карте при 152K `int8` KV и 100% резидентных экспертов:',
      abl1Title: 'A/B драфтеров — нативный MTP Q2_0 против 3 конфигов DFlash2 (контроль cvec=1, tok/s):',
      drafterCaption: 'Сравнение скорости нативного MTP Q2_0 и DFlash2 (tok/s)',
      thDrafter: 'Конфигурация драфтера',
      thColC: 'Код C',
      thColPy: 'Python',
      thColRu: 'Русский',
      thColThink: '<think>',
      thPrefill7k: '7K префилл',
      thDecode7k: '7K декод',
      abl2Title: 'Проекционный вектор (experimental_speed_projection, tok/s):',
      cvecCaption: 'experimental_speed_projection ВКЛ против ВЫКЛ',
      thSuite: 'Тест',
      thCvecOn: 'cvec=1 (ВКЛ)',
      thCvecOff: 'cvec=0 (ВЫКЛ)',
      thDelta: 'Прирост (ВЫКЛ)',
      abl3Title: 'Точность KV-кэша и режим чтения PLE (152K контекст, 7K префилл):',
      memioCaption: 'Сравнение KV-кэша и PLE I/O',
      thSetting: 'Опция',
      thNotes: 'Примечание / VRAM',
      hSettings: 'Точные настройки',
      settingsLead: 'Полный набор флагов находится в `configs/env-flags.sh` и `configs/strata-iq3_s.json`. Вместе с R1–R5 активны штатные фьюжны `0.1.62`: `STRATA_LFUSE=1`, `STRATA_QFUSE=1`, `STRATA_Q8_PACKED=1`, `STRATA_FUSE_DECODE=1`, `STRATA_VERIFY_QDEDUP=1`, `STRATA_GR_V3=1`, `STRATA_GR_V3_PF=133`, `STRATA_QSA_SPLIT_ATTN=1`, `STRATA_EMBED_VRAM=1` (322 MiB).',
      settingsCaption: 'Продакшн-флаги sm_80 и измеренный эффект',
      thFlag: 'Флаг / параметр',
      thDefault: 'Значение',
      thDesc: 'Описание и измеренный эффект',
      hFast: 'Почему это быстро',
      fastIntro: 'На 70-SM GA100 за шиной PCIe 2.0 ×16 декод разреженного MoE одновременно упирается в полосу HBM2e, накладные расходы запуска CUDA-графа и квантование волн на 70 SM. Шесть точечных изменений дают +61.9% к базе 0.1.59.1:',
      hNeg: 'Что не помогло (чтобы вам не проверять заново)',
      negIntro: 'Каждая идея ниже была реализована, замерена профилировщиком на 70-SM GA100 (40 MB L2) и отключена из-за регрессии декода, префилла или логитов:',
      negCaption: 'Отклонённые оптимизации и их причины на 70-SM GA100',
      thRejected: 'Отклонённая оптимизация',
      thRegress: 'Измеренная регрессия',
      thCause: 'Причина на 70-SM GA100',
      hDocs: 'Документация',
      doc1: 'полные гайды рецепта на трёх языках',
      doc2: '4 unified-диффа ядер sm_80 R1–R5 + патч cmpunlocker HBM2e PLM',
      doc3: 'сырая JSON-телеметрия и воспроизводимый скрипт бенчмарка без зависимостей',
      doc4: 'env-flags.sh, strata-iq3_s.json, strata.service.example и 170tune-persist.conf.example',
      hCredits: 'Лицензии и благодарности',
      creditsBody: 'Кастомные патчи `sm_80` R1–R5, интеграция HBM2e PLM, бенчмарки и конфиги распространяются под лицензией MIT (© 2026 Dmitrii Alekhin,',
      creditsSuffix: '). Основано на проектах:',
      cred1: '(Niko1221, MIT)',
      cred5: 'сообщество CMP 170HX',
      sideAbout: 'О репозитории',
      sideDesc: 'Рецепт для одной CMP 170HX (64 GiB HBM2e, sm_80) + Strata v0.2.16 + Qwen3.8-Flash-Next IQ3_S: кастомные CUDA и Tensor Core ядра R1–R5, живой разгон HBM2e NDIV=70 (1 857.9 GB/s) и подтверждённые 220.9 tok/s.',
      sideMeta1: 'Лицензия MIT',
      sideMeta2: 'Проверено 2026-11-21 · 0 ECC/Xid',
      sideMeta3: '1× 64 GiB · 70 SM · PL 250 W',
      sideQuick: 'Краткая сводка',
      skPeak: 'Пик <think>',
      skSuites: 'C / RU / Py',
      skPrefill: '7K Префилл',
      skVram: 'Свободно VRAM',
      skPower: 'Мощность (PL 250 W)',
      sideFiles: 'Файлы репозитория',
      tableRows: [
        ['1 польз. · Код C (256 tok)', '131.9', '167.5–176.6', '176.9–177.0', '189.3–189.4', '201.1–201.7', '+52.9%'],
        ['1 польз. · Python (256 tok)', '134.9', '160.0–179.0', '159.7–160.5', '173.4–175.2', '181.1–185.4', '+37.4%'],
        ['1 польз. · Русский текст (256 tok)', '118.8', '162.6–163.1', '163.2–164.9', '178.8–178.9', '193.2–202.4', '+70.4%'],
        ['1 польз. · Рассуждения <think>', '136.4', '165.3', '187.4', '198.2', '220.9', '+61.9%'],
        ['Полоса HBM2e (mem_probe)', '1 700.8 GB/s', '1 700.8 GB/s', '1 700.8 GB/s', '1 857.9 GB/s', '1 857.9 GB/s', '+9.24%'],
        ['Резидентные эксперты MoE', '91.4% (22 472)', '100% (24 576)', '100% (24 576)', '100% (24 576)', '100% (0.0 MB подкачки)', 'Без пауз'],
        ['Свободно VRAM (в покое)', '6 481 MiB', '6 211–6 377 MiB', '5 659–5 883 MiB', '5 909 MiB', '6 387 MiB', '+478 MiB к R4'],
        ['Потребление (PL 250 W)', '250 W', '249 W', '238–246 W', '244 W', '249.5 W', 'В лимите 250 W']
      ],
      otherRows: [
        ['Код C (фиксированный T=4)', '210.9 tok/s (201.7 tok/s при динамическом --spec 5)'],
        ['7K префилл (int8 KV + direct PLE)', '3 885 tok/s против 3 467 tok/s (--kv k8v4, -10.8%) и 1 478.8 tok/s (--ple-io mmap, -61.9%)'],
        ['Квалификация HBM2e (NDIV=70)', '1 857.9 GB/s @ 1 890 MHz (243.05 нс против 248.69 нс); 170tune mclk-gate 70 4: 4/4 прогона (61 376 MiB) + 17 856 GEMM, 0 ECC / 0 Xid'],
        ['Запас VRAM и соседняя нагрузка', '6 387 MiB (6.24 GiB) свободно (Q6_PACKED=0 вернул +497 MiB, нетто +478 MiB к R4); ~2.6 GiB запаса поверх 3.6 GiB соседней нагрузки'],
        ['Потребление ОЗУ хоста', '7.9–8.1 GiB RSS с MALLOC_ARENA_MAX=2 (вместо 22.8 GiB RSS + 5.1 GiB swap)'],
        ['Мультимодальный vision (опц.)', 'Нативный CUDA strata-vision + BF16 mmproj: 1 351 MiB VRAM, старт за 2.3 с'],
        ['Латентность окна верификации', '12.39 мс/окно на высоком <think> (220.9 tok/s, ~238 токенов за 1 077.5 мс)']
      ],
      drafterRows: [
        ['Нативный MTP Q2_0 (--spec 4, cyrillic 24 576)', '173.5', '156.8', '152.7', '155.2', '3 804', '153.9'],
        ['DFlash2 (--spec 6, conf 0.35)', '162.8', '148.8', '122.5', '144.0', '3 728', '147.1'],
        ['DFlash2 (native head)', '156.1', '153.9', '117.2', '137.7', '—', '146.3'],
        ['DFlash2 (--spec 8, conf 0.70)', '167.7', '149.5', '120.8', '140.8', '—', '147.8']
      ],
      cvecRows: [
        ['Код Python (py_code)', '146.3', '170.6', '+16.6%'],
        ['Русский текст (ru_text)', '138.1', '163.1', '+18.1%'],
        ['Рассуждения <think>', '144.3', '165.3', '+14.6%'],
        ['7K декод', '148.1', '163.1', '+10.1%']
      ],
      memioRows: [
        ['--kv int8 (по умолчанию)', '3 885 tok/s', 'Lossless на 155 648 ctx; 6 339 MiB своб.; 155.2 <think>'],
        ['--kv k8v4', '3 467 tok/s', '-10.8% префилл; 7 039 MiB своб.; 149.7 <think>'],
        ['--ple-io direct (по умолчанию)', '3 885 tok/s', 'С --ple-row-cache 8388608; в 2.6× быстрее mmap'],
        ['--ple-io mmap', '1 478.8 tok/s', 'Падение 7K-префилла на -61.9%']
      ],
      settingsRows: [
        ['STRATA_SM80_GR_MMA', '3', 'R5 3-ядерный HC6 bf16 mma.sync.aligned.m16n8k16 (-0.89 мс @ T=4, -1.64 мс @ T=6, +13.3 tok/s, 0 differing; перекрывает GR_UP8=2 для T=1..8)'],
        ['STRATA_SM80_Q6_MMA + Q6_PACKED', '3 / 0', 'R5 int8 mma.m8n8k16 Q6_K output head (быстрее в 1.46–1.78×, -0.50 мс, +7.4 tok/s, освобождает +497 MiB VRAM, 6.1e-7 RMS)'],
        ['STRATA_SM80_GU_FAST', '2', 'R4 парный IQ3_S gate+up с 2 КБ grid в smem (-0.60 мс/окно, 96.5 → 83.9 мкс/слой @ T=4, bit-exact)'],
        ['STRATA_SM80_DOWN_STAGED', '2', 'R2/R4 16B cp.async IQ4_NL без спилла (REG:63 STACK:0, -0.32…-0.36 мс/окно, bit-exact)'],
        ['STRATA_SM80_GR_UP8 + GR_V3_PF', '2 / 133', 'R3/R4 8 потоков/строку gr_up без спилла (REG:80) в паре со штатным 0.1.62 1-волновым gr_down_v3 (-0.75…-0.84 мс, bit-exact)'],
        ['STRATA_SM80_MMVF_AUX', '1', 'R3/R4 513-блочный фьюжн роутера и гейта shared-эксперта для NT=2..8 (-0.13…-0.65 мс, -96…-192 запуска)'],
        ['--spec / --kv / --ple-io', '5 / int8 / direct', 'Нативный MTP Q2_0 (cyrillic 24 576, STRATA_SPEC_COST=1), 155 648 lossless int8 KV, direct NVMe PLE']
      ],
      fastItems: [
        ['R5 Tensor Core Hyper-Connections (STRATA_SM80_GR_MMA=3):', 'Единожды раскладывает FP32-активации в точный сплит xs_hi + xs_lo в горячем 40 МБ L2 GA100 и считает bf16 mma.sync.aligned.m16n8k16 без шаффлов: -0.89 мс @ T=4 и -1.64 мс @ T=6 (+13.3 tok/s, 0 differing).'],
        ['R5 int8 Tensor Core Q6_K output head (STRATA_SM80_Q6_MMA=3, Q6_PACKED=0):', 'Коалесцированный 32-битный стейджинг 2 блоков Q6_K (420 B) на варп + int8 mma.m8n8k16 (K=16 совпадает с субблоком Q6_K) ускоряет lm_head 248 320×2 560 в 1.46–1.78× (-0.50 мс, +7.4 tok/s) и освобождает +497 MiB VRAM (+478 MiB нетто к R4).'],
        ['Парный IQ3_S gate/up и cp.async IQ4_NL down (GU_FAST=2, DOWN_STAGED=2):', 'Кэширование только 2 КБ iq3s_grid в smem делит чтения xq пополам (-0.60 мс), а 16-байтный cp.async.ca для IQ4_NL убирает стек-спилл 48 B → 0 B (-0.36 мс), оба 100% bit-exact.'],
        ['Сетки под 70 SM и фьюжн запусков (GR_UP8=2, GR_V3_PF=133, MMVF_AUX=1):', 'Убирают хвосты волн 70+10 и объединяют 512 строк роутера + 1 гейт shared-эксперта в один запуск на 513 блоков (-96…-192 запуска/окно).'],
        ['Живой разгон HBM2e NDIV=70 (+9.24% полосы):', 'Открытие масок FBPA PLM в cmpunlocker даёт 170tune поднять HBM2e до проверенных 1 890 MHz (1 857.9 GB/s против 1 700.8 GB/s, 0 ECC/Xid), напрямую ускоряя memory-bound MoE-декод.'],
        ['Нативный MTP Q2_0 + --spec 5 + cvec=0:', 'После перевода HC6 и Q6_K на N=8 Tensor Cores переход с T=4 на T=5 обходится почти бесплатно (+8…+23 tok/s), а отключение experimental_speed_projection поднимает acceptance до 75.7–88.6%.']
      ],
      negRows: [
        ['80-блочные ядра (gr_up_v3_q32, STRATA_HC_PERSIST=2)', '+0.66…+0.85 мс/окно', 'Квантование хвоста на 70 SM: 80 блоков по 1 бл./SM делятся на 70 + 10 — во 2-й волне простаивают 60 SM (+ 96 барьеров grid_sync).'],
        ['Тяжёлый smem для IQ3_S (GU_STAGED=1..3, GU_ED=1)', '+0.05…+0.37 мс/окно', '32 gate + 32 up строки IQ3_S весят 70.4 КБ/блок (6.1× от IQ4_NL); прогон через smem + 2× __syncthreads() проигрывает 40 МБ L2 (~5 ТБ/с).'],
        ['Агрессивный hoisting регистров (GR_UP8=3, GR_V3_PF=3)', '+0.35…+0.51 мс/окно', 'Превышение 64 рег./поток (+20…+40 рег.) роняет occupancy с 4 до 1–2 блоков/SM.'],
        ['Скалярный int8 HC (HC_REQ8=1), EXPDEC, SH_STREAM, FUSE_HEAD_GR', '-10…-18% / +0.22…+1.2 мс', 'dot8q распаковывает int8 без dp4a; EXPDEC/MMVF_AUX=2 добавляют +0.32…+1.2 мс; SH_STREAM добавляет 96 конкурирующих событий; FUSE_HEAD_GR портит логиты.'],
        ['Тюненый DFlash2 (3 конфига) против нативного MTP Q2_0', '-10…-23.3% в RU и <think>', 'Нативный MTP Q2_0 со словарём cyrillic (acceptance 80–88.6%, ~1.0 мс/окно) победил все 3 конфигурации DFlash2.'],
        ['--kv k8v4, --ple-io mmap, experimental_speed_projection=1', '-10.8% / -61.9% префилл · +15% PPL', 'Lossless int8 KV помещается с запасом 6.24 GiB; direct PLE быстрее mmap в 2.6×; отключение cvec ускоряет MTP на +10.1%…+18.1%.']
      ]
    }
  };

  let currentLang = 'en';
  let hasNativePopover = Object.hasOwn(HTMLElement.prototype, 'popover');

  function resolveInitialLang() {
    const param = new URLSearchParams(window.location.search).get('lang');
    if (param && SUPPORTED_LANGS.includes(param)) return param;
    try {
      const saved = localStorage.getItem('cmp170hx-lang');
      if (saved && SUPPORTED_LANGS.includes(saved)) return saved;
    } catch { /* storage blocked */ }
    return 'en';
  }

  /* Safely render backtick-delimited inline code spans without innerHTML */
  function setRichText(node, text) {
    node.textContent = '';
    const parts = text.split(/(`[^`]+`)/g);
    for (const part of parts) {
      if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
        const code = document.createElement('code');
        code.textContent = part.slice(1, -1);
        node.append(code);
      } else if (part) {
        node.append(document.createTextNode(part));
      }
    }
  }

  function syncTableLabels(tableEl) {
    if (!tableEl) return;
    tableEl.querySelectorAll('thead th').forEach((th, idx) => {
      const label = th.textContent.trim().replace(/\\/g, '\\\\').replace(/"/g, '\\"');
      tableEl.style.setProperty(`--label-${idx + 1}`, `"${label}"`);
    });
  }

  function syncAllTableLabels() {
    document.querySelectorAll('.gh-table').forEach(syncTableLabels);
  }

  function renderTables(dict) {
    const pTable = document.getElementById('progression-table');
    const pBody = document.getElementById('progression-tbody');
    if (pBody) {
      pBody.textContent = '';
      for (const row of dict.tableRows) {
        const tr = document.createElement('tr');
        row.forEach((cell, idx) => {
          const el = document.createElement(idx === 0 ? 'th' : 'td');
          if (idx === 0) el.setAttribute('scope', 'row');
          else {
            el.classList.add('num-col');
            if (idx === 5) el.classList.add('is-win');
            if (idx === 6) el.classList.add('is-gain');
          }
          el.textContent = cell;
          tr.append(el);
        });
        pBody.append(tr);
      }
      syncTableLabels(pTable);
    }

    const oTable = document.getElementById('other-table');
    const oBody = document.getElementById('other-tbody');
    if (oBody) {
      oBody.textContent = '';
      for (const [k, v] of dict.otherRows) {
        const tr = document.createElement('tr');
        const th = document.createElement('th');
        th.setAttribute('scope', 'row');
        th.textContent = k;
        const td = document.createElement('td');
        td.textContent = v;
        tr.append(th, td);
        oBody.append(tr);
      }
      syncTableLabels(oTable);
    }

    const dTable = document.getElementById('drafter-table');
    const dBody = document.getElementById('drafter-tbody');
    if (dBody) {
      dBody.textContent = '';
      dict.drafterRows.forEach((row, rIdx) => {
        const tr = document.createElement('tr');
        row.forEach((cell, idx) => {
          const el = document.createElement(idx === 0 ? 'th' : 'td');
          if (idx === 0) el.setAttribute('scope', 'row');
          else {
            el.classList.add('num-col');
            if (rIdx === 0) el.classList.add('is-win');
          }
          el.textContent = cell;
          tr.append(el);
        });
        dBody.append(tr);
      });
      syncTableLabels(dTable);
    }

    const cTable = document.getElementById('cvec-table');
    const cBody = document.getElementById('cvec-tbody');
    if (cBody) {
      cBody.textContent = '';
      for (const row of dict.cvecRows) {
        const tr = document.createElement('tr');
        row.forEach((cell, idx) => {
          const el = document.createElement(idx === 0 ? 'th' : 'td');
          if (idx === 0) el.setAttribute('scope', 'row');
          else {
            el.classList.add('num-col');
            if (idx === 2) el.classList.add('is-win');
            if (idx === 3) el.classList.add('is-gain');
          }
          el.textContent = cell;
          tr.append(el);
        });
        cBody.append(tr);
      }
      syncTableLabels(cTable);
    }

    const mTable = document.getElementById('memio-table');
    const mBody = document.getElementById('memio-tbody');
    if (mBody) {
      mBody.textContent = '';
      dict.memioRows.forEach((row, rIdx) => {
        const tr = document.createElement('tr');
        row.forEach((cell, idx) => {
          const el = document.createElement(idx === 0 ? 'th' : 'td');
          if (idx === 0) el.setAttribute('scope', 'row');
          else if (idx === 1) {
            el.classList.add('num-col');
            if (rIdx === 0 || rIdx === 2) el.classList.add('is-win');
          }
          el.textContent = cell;
          tr.append(el);
        });
        mBody.append(tr);
      });
      syncTableLabels(mTable);
    }

    const sTable = document.getElementById('settings-table');
    const sBody = document.getElementById('settings-tbody');
    if (sBody) {
      sBody.textContent = '';
      for (const [flag, val, desc] of dict.settingsRows) {
        const tr = document.createElement('tr');
        const th = document.createElement('th');
        th.setAttribute('scope', 'row');
        const code1 = document.createElement('code');
        code1.textContent = flag;
        th.append(code1);
        const tdVal = document.createElement('td');
        const code2 = document.createElement('code');
        code2.textContent = val;
        tdVal.append(code2);
        const tdDesc = document.createElement('td');
        tdDesc.textContent = desc;
        tr.append(th, tdVal, tdDesc);
        sBody.append(tr);
      }
      syncTableLabels(sTable);
    }

    const fList = document.getElementById('fast-list');
    if (fList) {
      fList.textContent = '';
      for (const [title, body] of dict.fastItems) {
        const li = document.createElement('li');
        const strong = document.createElement('strong');
        strong.textContent = title + ' ';
        li.append(strong, document.createTextNode(body));
        fList.append(li);
      }
    }

    const nTable = document.getElementById('neg-table');
    const nBody = document.getElementById('neg-tbody');
    if (nBody) {
      nBody.textContent = '';
      for (const [opt, reg, cause] of dict.negRows) {
        const tr = document.createElement('tr');
        const th = document.createElement('th');
        th.setAttribute('scope', 'row');
        th.textContent = opt;
        const tdReg = document.createElement('td');
        tdReg.className = 'num-col is-regress';
        tdReg.textContent = reg;
        const tdCause = document.createElement('td');
        tdCause.textContent = cause;
        tr.append(th, tdReg, tdCause);
        nBody.append(tr);
      }
      syncTableLabels(nTable);
    }
  }

  function applyLanguage(lang, syncUrl = true, isInitial = false) {
    if (!SUPPORTED_LANGS.includes(lang)) lang = 'en';
    currentLang = lang;
    const dict = TRANSLATIONS[lang];

    document.documentElement.lang = lang;
    document.title = dict.pageTitle;

    document.querySelectorAll('.lang-btn').forEach((btn) => {
      btn.setAttribute('aria-pressed', String(btn.dataset.lang === lang));
    });

    // Skip full DOM rebuild on initial English load since HTML is pre-rendered statically
    if (!(isInitial && lang === 'en')) {
      document.querySelectorAll('[data-i18n]').forEach((node) => {
        const key = node.getAttribute('data-i18n');
        if (key && Object.hasOwn(dict, key)) {
          node.textContent = dict[key];
        }
      });

      document.querySelectorAll('[data-i18n-rich]').forEach((node) => {
        const key = node.getAttribute('data-i18n-rich');
        if (key && Object.hasOwn(dict, key)) {
          setRichText(node, dict[key]);
        }
      });

      document.querySelectorAll('[data-i18n-aria]').forEach((node) => {
        const key = node.getAttribute('data-i18n-aria');
        if (key && Object.hasOwn(dict, key)) {
          node.setAttribute('aria-label', dict[key]);
        }
      });

      renderTables(dict);
    } else {
      syncAllTableLabels();
    }

    try {
      localStorage.setItem('cmp170hx-lang', lang);
    } catch { /* ignore */ }

    if (syncUrl && window.location.protocol !== 'file:') {
      const url = new URL(window.location.href);
      url.searchParams.set('lang', lang);
      window.history.replaceState(null, '', url.toString());
    }
  }

  function initPopoverFallback() {
    if (hasNativePopover) return;
    document.addEventListener('click', (event) => {
      const trigger = event.target.closest('[popovertarget]');
      if (trigger) {
        const pop = document.getElementById(trigger.getAttribute('popovertarget'));
        if (pop && pop.hasAttribute('popover')) {
          pop.classList.toggle('is-fallback-open');
        }
        return;
      }
      document.querySelectorAll('[popover].is-fallback-open').forEach((pop) => {
        if (!pop.contains(event.target)) pop.classList.remove('is-fallback-open');
      });
    });
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') {
        document.querySelectorAll('[popover].is-fallback-open').forEach((pop) => {
          pop.classList.remove('is-fallback-open');
        });
      }
    });
  }

  function closePopover(el) {
    if (!el) return;
    if (hasNativePopover && typeof el.hidePopover === 'function') {
      try { el.hidePopover(); } catch { /* ignore */ }
    } else {
      el.classList.remove('is-fallback-open');
    }
  }

  function initNavbar() {
    const header = document.getElementById('site-header');
    const inner = header?.querySelector('.header-inner');
    const menu = document.getElementById('site-menu');
    const outline = document.getElementById('readme-outline');
    if (!header || !inner || !menu) return;

    let lastHeaderWidth = 0;

    function updateNavLayout(force = false) {
      const currentWidth = header.clientWidth;
      const isCurrentlyWide = header.classList.contains('is-wide');
      if (!force && !isCurrentlyWide && currentWidth <= lastHeaderWidth) return;
      lastHeaderWidth = currentWidth;

      const wasOpen = (hasNativePopover && menu.matches(':popover-open')) || menu.classList.contains('is-fallback-open');
      header.classList.add('is-measuring');
      header.classList.add('is-wide');
      menu.removeAttribute('popover');
      menu.classList.remove('is-fallback-open');

      const fits = inner.scrollWidth <= inner.clientWidth;

      if (fits) {
        header.classList.add('is-wide');
      } else {
        header.classList.remove('is-wide');
        menu.setAttribute('popover', 'auto');
        if (wasOpen) {
          if (hasNativePopover && typeof menu.showPopover === 'function') {
            try { menu.showPopover(); } catch { /* ignore */ }
          } else {
            menu.classList.add('is-fallback-open');
          }
        }
      }

      requestAnimationFrame(() => header.classList.remove('is-measuring'));
    }

    menu.addEventListener('click', (event) => {
      if (event.target.closest('a') && !header.classList.contains('is-wide')) {
        closePopover(menu);
      }
    });

    if (outline) {
      outline.addEventListener('click', (event) => {
        if (event.target.closest('a')) closePopover(outline);
      });
    }

    if ('ResizeObserver' in window) {
      const ro = new ResizeObserver(() => updateNavLayout(false));
      ro.observe(header);
      ro.observe(menu);
    }
    window.addEventListener('resize', () => updateNavLayout(true));
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(() => updateNavLayout(true));
    }
    updateNavLayout(true);
  }

  function initThemeToggle() {
    const btn = document.getElementById('theme-toggle');
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (!btn || !meta) return;

    function getSystemScheme() {
      return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
    }

    function getStoredScheme() {
      try {
        const val = localStorage.getItem('cmp170hx-color-scheme');
        return val === 'light' || val === 'dark' ? val : null;
      } catch {
        return null;
      }
    }

    btn.addEventListener('click', () => {
      const system = getSystemScheme();
      const rendered = getStoredScheme() ?? system;
      const target = rendered === 'dark' ? 'light' : 'dark';

      if (target === system) {
        try { localStorage.removeItem('cmp170hx-color-scheme'); } catch { /* ignore */ }
        meta.content = 'light dark';
      } else {
        try { localStorage.setItem('cmp170hx-color-scheme', target); } catch { /* ignore */ }
        meta.content = target;
      }
    });

    window.addEventListener('storage', (event) => {
      if (event.key === 'cmp170hx-color-scheme') {
        meta.content = event.newValue === 'light' || event.newValue === 'dark'
          ? event.newValue
          : 'light dark';
      }
    });
  }

  function initCopyButtons() {
    const timers = new WeakMap();
    let lastMessage = '';

    function legacyCopy(text) {
      const previousFocus = document.activeElement;
      const field = Object.assign(document.createElement('textarea'), { value: text });
      field.setAttribute('readonly', '');
      field.style.cssText = 'position:fixed;inset-block-start:0;opacity:0';
      document.body.append(field);
      field.select();
      try {
        return document.execCommand('copy');
      } finally {
        field.remove();
        if (previousFocus && typeof previousFocus.focus === 'function') {
          previousFocus.focus({ preventScroll: true });
        }
      }
    }

    function report(button, ok) {
      const tip = button.nextElementSibling;
      clearTimeout(timers.get(button));
      button.removeAttribute('data-copied');
      button.removeAttribute('data-failed');

      const dict = TRANSLATIONS[currentLang] || TRANSLATIONS.en;
      let message = ok ? dict.copiedMsg : dict.failedMsg;
      if (message === lastMessage) message += '\u00A0';
      lastMessage = message;

      if (tip) tip.textContent = '';
      void button.offsetWidth;
      button.setAttribute(ok ? 'data-copied' : 'data-failed', '');
      requestAnimationFrame(() => {
        if (tip) tip.textContent = message;
      });

      timers.set(button, setTimeout(() => {
        button.removeAttribute('data-copied');
        button.removeAttribute('data-failed');
        if (tip) tip.textContent = '';
      }, 2000));
    }

    async function copy(button, target) {
      const text = target.matches('input, textarea') ? target.value : target.innerText.trim();
      if (!text) return;
      try {
        if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
          await navigator.clipboard.writeText(text);
        } else if (!legacyCopy(text)) {
          throw new Error('Copy failed');
        }
        report(button, true);
      } catch {
        if (legacyCopy(text)) {
          report(button, true);
        } else {
          report(button, false);
        }
      }
    }

    if ('CommandEvent' in window) {
      document.addEventListener('command', (event) => {
        if (event.command === '--copy' && event.source && event.target) {
          copy(event.source, event.target);
        }
      }, true);
    } else {
      document.addEventListener('click', (event) => {
        if (event.defaultPrevented) return;
        const button = event.target.closest('button[command="--copy"]');
        if (!button) return;
        const target = document.getElementById(button.getAttribute('commandfor'));
        if (target) copy(button, target);
      });
    }
  }

  function initScrollSpy() {
    const sections = Array.from(document.querySelectorAll('.md-section[id]'));
    const navLinks = Array.from(document.querySelectorAll('#site-menu a[href^="#"]'));
    if (!('IntersectionObserver' in window) || !sections.length) return;

    const io = new IntersectionObserver((entries) => {
      const visible = entries
        .filter((e) => e.isIntersecting)
        .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
      if (!visible.length) return;
      const id = visible[0].target.id;
      navLinks.forEach((a) => {
        if (a.getAttribute('href') === `#${id}`) a.setAttribute('aria-current', 'location');
        else a.removeAttribute('aria-current');
      });
    }, { rootMargin: '-20% 0px -65% 0px', threshold: 0 });

    sections.forEach((sec) => io.observe(sec));
  }

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('.lang-btn').forEach((btn) => {
      btn.addEventListener('click', () => applyLanguage(btn.dataset.lang, true, false));
    });
    initPopoverFallback();
    initThemeToggle();
    initNavbar();
    initCopyButtons();
    initScrollSpy();
    applyLanguage(resolveInitialLang(), false, true);

    if (window.location.hash.length > 1) {
      const target = document.getElementById(decodeURIComponent(window.location.hash.slice(1)));
      if (target) {
        requestAnimationFrame(() => {
          target.scrollIntoView({ behavior: 'instant', block: 'start' });
        });
      }
    }
  });
})();
