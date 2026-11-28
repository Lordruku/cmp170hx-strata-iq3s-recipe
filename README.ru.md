# Рецепт оптимизации инференса: NVIDIA CMP 170HX (`sm_80`) + Strata `v0.2.16` + Qwen3.8-Flash-Next `IQ3_S`

> [English](README.md) · [繁體中文 (香港)](README.zh-HK.md) · **Русский** · [Интерактивная витрина (GitHub Pages)](https://lordruku.github.io/cmp170hx-strata-iq3s-recipe/)

**`220.9 tok/s`** `<think>` · **`202.4 tok/s`** русский текст · **`201.7 tok/s`** код C (fixed `T=4`: **`210.9 tok/s`**) · **`185.4 tok/s`** Python · **`1 857.9 GB/s`** HBM2e (`NDIV=70`) · **100% резидентных экспертов (`24 576 / 24 576`)** @ **152K `int8` KV** · **`249.5 W`** (`250 W` PL).

Воспроизводимый инженерный рецепт (патчи ядер `sm_80` R1–R5, разблокировка HBM2e PLM, шаблоны конфигов и скрипт бенчмарка) для локального инференса **Qwen3.8-Flash-Next GSQ-RCO `IQ3_S`** на одной карте **NVIDIA CMP 170HX (GA100 Ampere, `sm_80`, 70 SM, 64 GiB HBM2e)** под управлением **Strata `v0.2.16` (движок `0.1.62`)**.

---

## 1. Железо и конфигурация стека

На 70-SM ускорителе GA100 с 64 GiB HBM2e на шине PCIe 2.0 ×16 декодирование разреженной MoE-модели одновременно упирается в **пропускную способность HBM2e**, **накладные расходы узлов CUDA-графа** и **квантование волн на 70 SM**. Каждая оптимизация проверена на численный паритет (`100% bit-exact` или `max_abs/rms ≤ 6.1e-7` для MMA) и замерена `2026-11-21` на 4 классах задач: код C, Python, русский технический текст и рассуждения `<think>`.

| Компонент | Проверенные параметры продакшена |
|---|---|
| **GPU** | **NVIDIA CMP 170HX** (GA100 Ampere, `sm_80`, 70 SM), **64 GiB HBM2e**, PCIe 2.0 ×16 |
| **Разгон HBM2e** | **`NDIV=70` @ `1 890 MHz`** → **`1 857.9 GB/s`** реальной полосы `mem_probe` (против `1 700.8 GB/s` в стоке `NDIV=64` @ `1 728 MHz`, **`+9.24%` / `+157.1 GB/s`**, латентность `248.69 → 243.05 ns`). Проверено `170tune mclk-gate 70 4`: **4/4 полных прогона `61 376 MiB` VRAM + `17 856` GEMM `compute_check`, 0 битых элементов, 0 ошибок ECC/Xid**. |
| **Частоты и питание** | Power Limit **`250 W`** (`-pm 1 -pl 250`), лок частоты **`1 695 MHz`** (`-lgc 1695,1695`), сдвиг VF-кривой `170tune` **`+200 MHz`** (`1 665–1 680 MHz` под нагрузкой при `249.5 W`). |
| **Хост-система** | Intel Xeon E5-2680 v4 (14C / 28T, governor `performance`), 32 GiB DDR4 ECC (`7.9–8.1 GiB` RSS с `MALLOC_ARENA_MAX=2` вместо `22.8 GiB` RSS + `5.1 GiB` swap), 256 GB NVMe (`--ple-io direct`). |
| **Движок** | **Strata `v0.2.16` (engine `0.1.62`)**, нативная сборка под `sm_80` (CUDA 13.0) + 4 унифицированных патча R1–R5 (`patches/`) + опциональный нативный CUDA `strata-vision` (`1 351 MiB` VRAM, старт `2.3 с`). |
| **Модель** | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` — **`IQ3_S`** (`3.66 bpw`, калибровка GSQ + RCO на 2 048 сэмплах). |
| **Драфтер** | Нативный **MTP `Q2_0`** (`"drafting": "mtp"`, `--spec 5 --spec-min-p 0.5 --mtp-q4 all --mtp-hnorm stream`, словарь `draft_vocab: "cyrillic"`, 24 576 токенов RU + EN + код). |
| **Контекст и резидентность** | **`155 648` токенов (152K, lossless `--kv int8`)**, **100% экспертов в HBM2e (`24 576 / 24 576`)**, **`0.0 MB` подкачки экспертов с диска/PCIe**, zero-doorbell CUDA graph, **`6 387 MiB` (`6.24 GiB`) свободной VRAM** (`~2.6 GiB` запаса поверх соседней GPU-нагрузки на `3.6 GiB`). |

---

## 2. Прогрессия замеров (`0.1.59.1` → `R5 Tensor Cores + --spec 5`)

Замеры выполнены `2026-11-21` на прогретой карте при жадном декодировании (`temperature=0.0`, лимит 256 токенов). Структурированный датасет: [`benchmarks/results.json`](benchmarks/results.json).

| Метрика | База (`0.1.59.1`, `262K`, `91.4%` эксп., `cvec=1`) | Сток `0.1.62` (`152K`, `100%` эксп., `cvec=0`) | `sm_80` R1–R3 (`NDIV=64`) | `sm_80` R4 + `NDIV=70` (`1 890 MHz`) | **R5 Tensor Cores (`GR_MMA=3` + `Q6_MMA=3` + `--spec 5` + `NDIV=70`)** | Прирост R5 к R1–R3 / к `0.1.59.1` |
|---|---|---|---|---|---|---|
| **Код C (`c_code`, 256 tok)** | `131.9 tok/s` | `167.5–176.6 tok/s` | `176.9–177.0 tok/s` | `189.3–189.4 tok/s` | **`201.1–201.7 tok/s`** *(fixed `T=4`: **`210.9 tok/s`**)* | **+14.0% / +52.9%** |
| **Код Python (`py_code`, 256 tok)** | `134.9 tok/s` | `160.0–179.0 tok/s` | `159.7–160.5 tok/s` | `173.4–175.2 tok/s` | **`181.1–185.4 tok/s`** | **+15.5% / +37.4%** |
| **Русский текст (`ru_text`, 256 tok)** | `118.8 tok/s` | `162.6–163.1 tok/s` | `163.2–164.9 tok/s` | `178.8–178.9 tok/s` | **`193.2–202.4 tok/s`** | **+22.7% / +70.4%** |
| **Рассуждение `<think>` (`high`)** | `136.4 tok/s` | `165.3 tok/s` | `187.4 tok/s` | `198.2 tok/s` | **`220.9 tok/s`** *(EOS ~238 tok, `1 077.5 мс`, `12.39 мс/окно`)* | **+17.9% / +61.9%** |
| **Полоса HBM2e (`mem_probe`)** | `1 700.8 GB/s` | `1 700.8 GB/s` | `1 700.8 GB/s` | `1 857.9 GB/s` | **`1 857.9 GB/s`** (`NDIV=70`, `1 890 MHz`) | **+9.24% (+157.1 GB/s)** |
| **Эксперты в VRAM** | `22 472 / 24 576` (`91.4%`) | `24 576 / 24 576` (`100%`) | `24 576 / 24 576` (`100%`) | `24 576 / 24 576` (`100%`) | **`24 576 / 24 576` (`100%`, `0.0 MB` подкачки)** | **Zero disk/PCIe paging** |
| **Свободно VRAM (steady-state)** | `6 481 MiB` | `6 211–6 377 MiB` | `5 659–5 883 MiB` | `5 909 MiB` | **`6 387 MiB`** *(`+478 MiB` нетто к R4; `Q6_PACKED=0` вернул `+497 MiB`)* | **`6.24 GiB` своб. (`~2.6 GiB` сверх `3.6 GiB`)** |
| **Потребление (`250 W` PL)** | `250 W` | `249 W` | `238–246 W` | `244 W` | **`249.5 W`** (`1 665 MHz`) | **В лимите 250 W** |

> **Примечания:** у стокового `0.1.62` на Python наблюдался широкий разброс acceptance MTP между прогонами (`160.0–179.0 tok/s`), тогда как `R1–R3` (`159.7–160.5`) и `R4` (`173.4–175.2`) стабилизировали разброс перед выходом `R5` на `181.1–185.4 tok/s`. В тесте `<think>` жадная генерация завершилась по естественному EOS (~238 токенов за `1 077.5 мс`) в рамках лимита 256 токенов.

---

## 3. Кастомные CUDA и Tensor Core ядра `sm_80` (R1–R5)

| Этап | Флаг и патч | Архитектура ядра | Измеренный эффект и точность |
|---|---|---|---|
| **R5** | `STRATA_SM80_GR_MMA=3`<br>([`sm80-r1-r5-fused-gr.diff`](patches/sm80-r1-r5-fused-gr.diff)) | 3-ядерный конвейер `HC6` (`sm80_gr_norm_bf16` + `sm80_gr_down_mma_v2` + `sm80_gr_up_mma`) на **`bf16 mma.sync.aligned.m16n8k16`**. Точный 2-компонентный сплит FP32-активаций `xs_hi + xs_lo` готовится один раз в горячий 40 МБ L2, веса `uint4` подаются прямо в `mma` без shuffle — окна `T=1..8` идут почти по цене `T=1` (перекрывает `GR_UP8=2` для `T=1..8`). | **`-0.89 мс/окно`** при `T=4` (`33.20 → 24.30 мкс`), **`-1.64 мс`** при `T=6` (`44.22 → 27.09 мкс`), **`+13.3 tok/s`**, **`0 differing`** в `gr_v3_screen`. |
| **R5** | `STRATA_SM80_Q6_MMA=3` + `STRATA_Q6_PACKED=0`<br>([`sm80-r5-native-mmvq-q6-mma.diff`](patches/sm80-r5-native-mmvq-q6-mma.diff)) | `sm80_q6_k_mma_v3_kernel`: 1-варповый коалесцированный 32-битный стейджинг пары блоков `Q6_K` (`420 B = 105 uint32_t`) в `smem` + аппаратный **`int8 mma.sync.aligned.m8n8k16`** (`K=16` точно совпадает с 16-элементным субблоком скейла `Q6_K`). Адаптивный диспетчер в `native_mmvq_il`: `1.20–1.50×` на плотных матрицах `4096..10240` и `1.46–1.78×` на `output head` (`547 мкс` против `796–1 007 мкс`). | **`-0.50 мс/окно`** (**`+7.4 tok/s`**), **`+497 MiB`** освобождено от `STRATA_Q6_PACKED=1` (`+478 MiB` нетто к R4), **`max_abs/rms = 6.1e-7`**. |
| **R5** | `--spec 5` + `STRATA_SPEC_COST=1` | После перевода HC и `Q6_K` на `N=8` Tensor Cores шаг `T=4 → T=5` стал почти бесплатным, ускоряя все 4 класса задач без просадок. | **`+8…+23 tok/s`** (`c_code 201.7`, `ru_text 202.4`, `think_hi 220.9 tok/s`). |
| **R4** | `STRATA_SM80_GU_FAST=2`<br>([`sm80-r1-r5-iq-kernels.diff`](patches/sm80-r1-r5-iq-kernels.diff)) | `sm80_gu_swiglu_iq3s_fast512_kernel<false>`: стейджит в `smem` только `iq3s_grid[512]` (`2 КБ`, 1 загрузка/поток в прологе, 0 лишних барьеров) и декодирует пары весов `gate + up` `IQ3_S` совместно, деля чтения активаций `xq` пополам и убирая 80 глобальных `LDG` на цикл. | **`-0.60 мс/окно`** (`96.5 → 83.9 мкс/слой` при `T=4`), **100% bit-exact**. |
| **R2+R4** | `STRATA_SM80_DOWN_STAGED=2`<br>([`sm80-r1-r5-iq-kernels.diff`](patches/sm80-r1-r5-iq-kernels.diff)) | `sm80_down_iq4nl_staged_ed_kernel`: 16-байтный `cp.async.ca.shared.global` для 32 строк `IQ4_NL` (`11 520 B`) параллельно с 4 парами варпов `ed_stage_entry<20, false>`; убран стек-спилл `48 B → 0 B` (`13 STL + 3 LDL → 0`, **`REG: 63, STACK: 0`**). | **`-0.32…-0.36 мс/окно`** (`+3…+7 tok/s`), **100% bit-exact**. |
| **R3+R4** | `STRATA_SM80_GR_UP8=2` (в паре со штатным `STRATA_GR_V3_PF=133`)<br>([`sm80-r1-r5-fused-gr.diff`](patches/sm80-r1-r5-fused-gr.diff)) | `8` потоков/строку (`5` hoisted `uint4`, 100% активных потоков в варпе) с `__launch_bounds__(256, 3)` без стек-спилла (`REG: 80, STACK: 0`) + штатный `0.1.62` 1-волновый `RB=true` `gr_down_v3` для 70 SM (`84` блока при `T=2..3`, `44` при `T>=4`). | **`-0.75…-0.84 мс/окно`** (`38.91 → 33.36 мкс` при `T=4`), **100% bit-exact**. |
| **R3+R4** | `STRATA_SM80_MMVF_AUX=1`<br>([`sm80-r1-r5-native-bf16.diff`](patches/sm80-r1-r5-native-bf16.diff)) | `sm80_bf16_f32_mmvf_multi_aux_kernel<2..8>`: 513-блочное ядро `STRATA_SMALL_UNR` для 512 строк роутера + 1 строки гейта shared-эксперта (`REG: 32..42, STACK: 0`, `0 КБ` smem). | **`-0.13…-0.65 мс/окно`** (**`-96…-192` запусков ядер/окно**), **100% bit-exact**. |

Штатные фьюжны `0.1.62`, включённые вместе с R1–R5: `STRATA_LFUSE=1`, `STRATA_QFUSE=1`, `STRATA_Q8_PACKED=1`, `STRATA_FUSE_DECODE=1`, `STRATA_VERIFY_QDEDUP=1`, `STRATA_GR_V3=1`, `STRATA_GR_V3_PF=133`, `STRATA_QSA_SPLIT_ATTN=1` и `STRATA_EMBED_VRAM=1` (`322 MiB` эмбеддингов в HBM2e).

---

## 4. Неудачные эксперименты (Negative Results) — что не сработало на 70-SM GA100 и почему

| Отвергнутый вариант | Замер деградации | Причина провала на GA100 (70 SM, 40 MB L2) |
|---|---|---|
| **80-блочные ядра (`gr_up_v3_q32_kernel`, `STRATA_HC_PERSIST=2`)** | **Медленнее на `+0.66…+0.85 мс/окно`** | **Хвостовая волна `70 + 10`:** при 1 блоке/SM 80 блоков идут в 2 волны, во 2-й волне **60 из 70 SM простаивают** (в persistent-режиме ещё и ждут на 96 глобальных `grid_sync`). |
| **Тяжёлый `smem`-стейджинг (`STRATA_SM80_GU_STAGED=1/2/3`, `STRATA_SM80_GU_ED=1`)** | **Медленнее на `+0.05…+0.37 мс/окно`** | **40 MB L2 (`~5 ТБ/с`) быстрее тяжёлого `smem`:** 32 строки gate + 32 строки up `IQ3_S` весят **`70.4 КБ`/блок** (`6.1×` больше `IQ4_NL`). Прогон `70.4 КБ` через `smem` + два `__syncthreads()` на 512 потоков проигрывает прямому кэшу L1/L2 GA100. |
| **Агрессивный регистровый prefetch (`STRATA_SM80_GR_UP8=3`, `STRATA_GR_V3_PF=3`)** | **Медленнее на `+0.35…+0.51 мс/окно`** | **Выход за бюджет `64 regs/thread`:** hoisting `ppv[5][4]` (+20 рег.) или `wq[10]` (+40 рег. поверх `40 КБ` smem) роняет occupancy с 4 до 1–2 блоков/SM. |
| **Встроенный `int8` HC (`STRATA_HC_REQ8=1`, `STRATA_HC_Q8=1`)** | **Медленнее на `-10…-18%`** | `dot8q` распаковывает `int8 → float` побайтово в скалярные FMA без аппаратного `dp4a`, тратя больше тактов ALU, чем чтение `BF16`. |
| **Встроенный `STRATA_EXPDEC*` и `STRATA_SM80_MMVF_AUX=2`** | **Медленнее на `+0.32 мс` / `+0.7…+1.2 мс`** | `STRATA_GU_SWIGLU=1` обходит `expdec_gu`, а `expdec_d20` всё равно читает `IQ4_NL` по 2 байта; `MMVF_AUX=2` (`40 КБ` smem + 1 ULP) проигрывает `0 КБ` smem bit-exact `MMVF_AUX=1`. |
| **`STRATA_GR_V3_QFUSE=1/2`, `STRATA_MMVF_ROWS`, `STRATA_SH_STREAM`, `STRATA_FUSE_HEAD_GR`** | **Медленнее на `+0.07…+0.46 мс/окно` / порча логитов** | `STRATA_QIL=1` уже требует чередующегося `xil_`, `gr_q8_tail` `__threadfence()` + атомики тормозят `gr_up`, `STRATA_SH_STREAM=1` добавляет 96 пар событий на те же 70 SM, а `STRATA_FUSE_HEAD_GR=1` портит логиты на CUDA. |
| **`DFlash2` (3 конфига) против нативного `MTP Q2_0`** | **Медленнее на `-10…-23.3%` (RU / `<think>`)** | В 3 проверенных режимах `DFlash2` (`--spec 6 conf 0.35`, `native head`, `--spec 8 conf 0.70`) нативный `MTP Q2_0` (`cyrillic`, `~1.00 мс/окно`, acceptance `80–88.6%`) победил во всех тестах (`RU: 152.7 против 117.2–122.5`, `<think>: 155.2 против 137.7–144.0`). |
| **`--kv k8v4` и `--ple-io mmap`** | **Префилл 7K хуже на `-10.8%` / `-61.9%`** | На 152K при 64 GiB HBM2e lossless `--kv int8` уже оставляет `6.24 GiB` (`6 387 MiB`) свободно; `--ple-io mmap` обрушил 7K-префилл в `2.6×` (`3 885 → 1 478.8 tok/s`) против `direct` + `--ple-row-cache 8388608`. |
| **Проекционный вектор (`experimental_speed_projection=1`)** | **`+15%` регрессии code PPL и `-9.2…-15.3%` скорости MTP при включении** | Отключение вектора (`cvec=0`) сохраняет качество кода, поднимает acceptance MTP с `64.3–71.7%` до `75.7–80.9%` и даёт `+10.1…+18.1%` tok/s (`py_code 146.3 → 170.6`, `ru_text 138.1 → 163.1`, `<think> 144.3 → 165.3`, `decode_7k 148.1 → 163.1 tok/s`). |

---

## 5. Живой разгон HBM2e (`NDIV=70`, `1 857.9 GB/s`, 0 ошибок)

1. Примените [`patches/cmpunlocker-hbm2e-plm.patch`](patches/cmpunlocker-hbm2e-plm.patch) к `kernel_gsp.c` (`open-gpu-kernel-modules 610.57.04` в `cmpunlocker`), добавив `0x009a0168U` (`FBPA_MEM`) и `0x009a3c7cU` (`FBPA_PLL`) в `plmTable[]`.
2. Пересоберите и перезагрузите `nvidia.ko` на лету (`modprobe -r` / `modprobe` без ребута), проверьте `fbpa_regs`.
3. Установите [`170tune`](https://github.com/cachenetics/170tune), сохраните стоковый снапшот и **обязательно провалидируйте ваш конкретный экземпляр карты**:

```bash
sudo 170tune preflight
sudo 170tune snapshot-stock
sudo 170tune mclk-gate 70 4      # 4/4 прогона 61 376 MiB VRAM + 17 856 GEMM compute_check
sudo 170tune gate 200 1695 4
```

4. Сохраните профиль по шаблону [`configs/170tune-persist.conf.example`](configs/170tune-persist.conf.example) (`NDIV=70`, `OFFSET=200`, `CLK=1695`).

---

## 6. Быстрый старт и воспроизводимый бенчмарк

1. Подготовьте апстрим [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.16`), скачайте шарды `IQ3_S` + `mmproj` с [`ISTA-DASLab`](https://huggingface.co/ISTA-DASLab), соберите Strata-пак и MTP runtime, затем примените 4 патча `sm_80` и соберите Strata нативно (`-DCMAKE_CUDA_ARCHITECTURES=80`, CUDA 13.0) — см. [`patches/README.md`](patches/README.md).
2. Настройте пути в [`configs/strata-iq3_s.json`](configs/strata-iq3_s.json) и запустите сервер (Терминал 1) через [`configs/strata.service.example`](configs/strata.service.example) (создав пользователя `strata`, `/opt/strata/venv` и `/var/log/strata/`) или `source configs/env-flags.sh`.
3. Запустите автономный бенчмарк (Терминал 2, только стандартная библиотека Python 3.10+):

```bash
python3 benchmarks/bench_strata.py \
  --base-url http://127.0.0.1:5000 \
  --model qwen3.8-flash-next-iq3_s \
  --runs 2 \
  --with-prefill \
  --output my-cmp170hx-run.json
```

---

## 7. Структура репозитория

```text
cmp170hx-strata-iq3s-recipe/
├── README.md                              # Английский гайд
├── README.zh-HK.md                        # Китайский (Гонконг) гайд
├── README.ru.md                           # Русский гайд
├── CITATION.cff                           # Метаданные для цитирования
├── LICENSE                                # Лицензия MIT
├── configs/                               # Шаблоны strata-iq3_s.json, env-flags.sh, systemd, 170tune
├── patches/                               # 4 unified diff sm_80 (R1–R5) + cmpunlocker PLM + README
├── benchmarks/                            # results.json и bench_strata.py
└── docs/                                  # Трёхъязычная GitHub Pages витрина (index.html, styles.css, app.js)
```

---

## 8. Атрибуция апстрима

Репозиторий содержит кастомные патчи `sm_80` (R1–R5), интеграцию разблокировки HBM2e PLM, систематические A/B-замеры, разбор негативных результатов и продакшен-конфигурацию авторства **Дмитрия Алехина (Dmitrii Alekhin)**. Права на базовые апстрим-проекты принадлежат их авторам:

- **Strata (`v0.2.16` / `0.1.62`)**: [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (MIT)
- **Модель и квантизация**: Qwen Team & [`ISTA-DASLab`](https://huggingface.co/ISTA-DASLab) (`Qwen3.8-Flash-Next-GSQ-RCO-GGUF`, `IQ3_S`)
- **Разблокировка CMP 170HX**: [`amoghmunikote/cmpunlocker`](https://github.com/amoghmunikote/cmpunlocker) (64 GiB BAR1 — `asm64-hooligan`)
- **Userspace-тюнинг и квалификация HBM2e**: [`cachenetics/170tune`](https://github.com/cachenetics/170tune)
- **Сообщество CMP 170HX**: [`cmp.wiki`](https://cmp.wiki/)

---

## 9. Автор и контакты

**Dmitrii Alekhin**  
Email: [DmitryAlekhinUS@gmail.com](mailto:DmitryAlekhinUS@gmail.com)  
Лицензия: [MIT License](LICENSE)
