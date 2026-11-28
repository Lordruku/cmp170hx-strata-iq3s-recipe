#!/usr/bin/env bash
# Verified Strata v0.2.16 (engine 0.1.62) + custom sm_80 (R1-R5) production flags
# Target hardware: NVIDIA CMP 170HX (GA100, sm_80, 70 SM, 64 GB HBM2e @ NDIV=70)
# Usage: source configs/env-flags.sh

# --- Host memory allocator (cuts RSS from ~22.8 GiB to ~8.0 GiB on multi-thread hosts) ---
export MALLOC_ARENA_MAX=2

# --- Core engine, prefill, PLE & conversation cache ---
export STRATA_OWNED_PRICE=exact
export STRATA_GRAPH_PRIO=1
export STRATA_QIL=1
export STRATA_MMVQ_IL_PF=1
export STRATA_PF_FUSED=1
export STRATA_PF_FUSED_NT=256
export STRATA_PF_BATCH=256
export STRATA_PF_FUSED_WS=1
export STRATA_GDN_TC=1
export STRATA_PLE_COMPACT=1
export STRATA_PLE_COPY_STREAM=1
export STRATA_EMBED_VRAM=1
export STRATA_DEQUANT_SIDE=1
export STRATA_CKPT_ASYNC=1
export STRATA_PARK_ASYNC=1
export STRATA_CKPT_GATHER=1
export STRATA_CKPT_POOL=1
export STRATA_SIDE_MIXER=2
export STRATA_ATTN_DAILY=1
export STRATA_GR_UP75=1
export STRATA_GR_DOWN_TG=2
export STRATA_GU_SWIGLU=1
export STRATA_GR_UP_WIDE=1
export STRATA_QSA_ROWS=1
export STRATA_B6_MMVQ_ROWS=1
export STRATA_SMALL_UNR=3
export STRATA_HC_UPMIX=1
export STRATA_SPEC_COST=1

# --- Upstream 0.1.62 decode fusions ---
export STRATA_LFUSE=1
export STRATA_QFUSE=1
export STRATA_Q8_PACKED=1
export STRATA_Q6_PACKED=0        # Disabled in R5: STRATA_SM80_Q6_MMA=3 is faster AND frees +497 MiB VRAM
export STRATA_FUSE_DECODE=1
export STRATA_VERIFY_QDEDUP=1
export STRATA_GR_V3=1
export STRATA_GR_V3_PF=133      # 70-SM 1-wave RB=true gr_down_v3 (avoids PF=3 register spill)
export STRATA_QSA_SPLIT_ATTN=1

# --- Custom sm_80 R1-R4 CUDA kernels (100% bit-exact vs stock) ---
export STRATA_SM80_DOWN_STAGED=2 # 16-byte cp.async staged IQ4_NL down projection (REG: 63, STACK: 0)
export STRATA_SM80_GR_UP8=2      # 8 threads/row gr_up (REG: 80, STACK: 0)
export STRATA_SM80_MMVF_AUX=1    # 513-block fused router + shared-expert gate (NT=2..8, -96..-192 launches)
export STRATA_SM80_GU_FAST=2     # Paired IQ3_S gate/up+SwiGLU with 2 KB smem iq3s_grid[512]

# --- Custom sm_80 R5 Tensor Core kernels ---
export STRATA_SM80_GR_MMA=3      # 3-kernel HC6 bf16 mma.sync.aligned.m16n8k16 (0 differing)
export STRATA_SM80_Q6_MMA=3      # 1-warp 420 B coalesced Q6_K + int8 mma.sync.aligned.m8n8k16 (max_abs/rms 6.1e-7)
