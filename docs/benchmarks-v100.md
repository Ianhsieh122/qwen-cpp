# Benchmarks on 2× V100

Detailed measurements behind the summary in the [README](../README.md). Two models are
covered: **Qwen4-35B-A3B** (server throughput, current build) and **Qwen 3.5 / 3.8 27B**
(`llama-bench` against official `llama.cpp`, older commit).

> All numbers are single-rig measurements on one quantisation and one build. Copy the
> commands, not the conclusions — accelerator throughput does not transfer between
> topologies, and a PCIe 2.0 x1 link in particular is not a normal configuration.

---

## 1. Qwen4-35B-A3B — end-to-end `llama-server`

Measured through `/v1/chat/completions` on an already-running server, reading the
per-request `timings` object. Sequential requests, one slot, real source files as prompt
corpus (so QSA sparsity and MTP acceptance see realistic code context).

- **Model:** `Qwen4-35B-A3B-UD-Q4_K_M.gguf` (2 shards, ~4-bit)
- **Hardware:** 2× Tesla V100-SXM2-16GB (TCC), ~14.8 GB resident per card; an RTX 3070 is
  also installed in the host. Driver 561.17.
- **Server:** `b14047-1cac971ea` (the `v0.1.4` commit), `-c 163840`, `--backend-sampling`,
  speculative decoding with `draft-mtp`.
- **Sampling:** `temperature 1.0`, `top_p 0.95`, `top_k 20`, `min_p 0` for the production
  rows; `temperature 0` for the greedy row. Thinking enabled.
- **Measured:** 2026-12-05.

| Workload | Prompt tokens | Prefill (t/s) | Decode (t/s) | Generated | Draft accepted |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 2a short, greedy — **first request, cold** | 316 | 206.0 | 81.45 | 256 | 55.2% |
| 2b short, production sampling | 316 | 402.5 | 81.95 | 256 | 51.2% |
| 3a ~4K prompt | 4,037 | 1,474.1 | 66.58 | 256 | 51.6% |
| 3b ~16K prompt | 17,076 | 1,617.7 | 60.30 | 256 | 52.2% |
| 4a ~32K prompt | 34,471 | 1,471.5 | 74.60 | 384 | 61.7% |
| 4b ~56K prompt | 58,174 | 1,447.1 | 64.20 | 512 | 54.3% |
| 4c ~56K prompt, prefix cached | 58 | 73.0 | 69.57 | 512 | 63.0% |
| 4d ~56K prompt with tool schemas | 58,762 | 1,626.8 | 50.70 | 256 | 52.8% |
| 5 1K-token generation at ~16K context | 17,103 | 1,630.5 | 61.60 | 1,024 | 54.1% |

Reading the table:

- **The first request is cold.** Row 2a pays CUDA graph capture and first-touch costs; it
  is not a model property. Everything after it is warm.
- **Decode is not monotonic in context.** It tracks draft acceptance and run length, not
  prompt size. Row 4a decodes faster than 3b because its MTP draft was accepted 61.7% of
  the time instead of 52.2%, and it generated 384 tokens instead of 256.
- **Row 4c's prefill is not a 56K prefill.** Only 58 tokens were re-processed; 58,173 came
  from the prompt-prefix cache. The 73 t/s is the cost of those 58 tokens.
- **These are throughput numbers only.** Generation budgets were consumed by reasoning
  tokens (thinking enabled), so the run says nothing about answer quality.

Reproduce by starting the server with the Qwen4 profile from the README and issuing
sequential chat requests, or with `llama-bench` for a cache-free comparison:

```bash
llama-bench -m Qwen4-35B-A3B-UD-Q4_K_M.gguf -sm layer -ts 1/1 -ngl 99 -fa 1 \
  -b 8192 -ub 1024 -ctk q8_0 -ctv q8_0 -p 512,2048,4096,8192 -n 0 -r 3 -ncmoe 16
llama-bench -m Qwen4-35B-A3B-UD-Q4_K_M.gguf -sm layer -ts 1/1 -ngl 99 -fa 1 \
  -b 8192 -ub 1024 -ctk q8_0 -ctv q8_0 -p 0 -n 64 -d 0,8192,32768,65536 -r 3 -ncmoe 16
```

`llama-bench` does not run MTP speculation, so its decode numbers are lower than the
server table above and closer to comparable upstream builds.

---

## 2. Qwen 3.5 / 3.8 27B — `qwen-cpp` vs official `llama.cpp`

- **Model:** `Qwen3.8-27B-UD-Q4_K_XL.gguf` (16.34 GiB, 27.32B params, hybrid GDN + GQA-6 `D=256`)
- **Hardware:** 2× Tesla V100-SXM2-16GB (`sm_70`, PCIe 2.0 x1); MTP rows add an RTX 3070 on `CUDA2`
- **Comparison:** `qwen-cpp` `235aaeca5` vs official prebuilt `llama.cpp` `b12721` (`79c69f4b0`)

> **Provenance.** Measured at `235aaeca5`. The optimisations listed in the README's
> *What changed* section landed **after** that commit and are **not** included here.

### 2.1 Prompt prefill (`llama-bench`)

![Prompt prefill throughput on 2x V100](assets/bench-prefill-v100.png)

| KV cache | Test | `llama.cpp` `b12721` (t/s) | `qwen-cpp` `235aaeca5` (t/s) | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| `F16` | `pp512` | 842.14 ± 7.18 | 824.46 ± 6.45 | 0.98× (-2.1%) |
| `F16` | `pp2048` | 996.89 ± 2.55 | **1268.40 ± 2.18** | **1.27× (+27.2%)** |
| `F16` | `pp4096` | 1036.17 ± 3.39 | **1105.43 ± 2.47** | **1.07× (+6.7%)** |
| `F16` | `pp8192` | 920.55 ± 2.70 | **1115.48 ± 20.43** | **1.21× (+21.2%)** |
| `Q8_0` | `pp512` | 836.27 ± 7.23 | 819.56 ± 6.10 | 0.98× (-2.0%) |
| `Q8_0` | `pp2048` | 988.90 ± 1.98 | **1192.53 ± 108.09** | **1.21× (+20.6%)** |
| `Q8_0` | `pp4096` | 1021.10 ± 6.21 | **1094.36 ± 4.45** | **1.07× (+7.2%)** |
| `Q8_0` | `pp8192` | 905.58 ± 1.47 | **1097.25 ± 17.72** | **1.21× (+21.2%)** |

### 2.2 Long-context token generation (`0` → `64K`)

![Long-context decode scaling on 2x V100](assets/bench-long-context-v100.png)

| KV cache | Context depth | `llama.cpp` `b12721` (t/s) | `qwen-cpp` `235aaeca5` (t/s) | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| `F16` | `0` | 32.16 ± 0.04 | 31.40 ± 0.06 | 0.98× (-2.4%) |
| `F16` | `8,192` | 30.88 ± 0.22 | 30.54 ± 0.12 | 0.99× (-1.1%) |
| `F16` | `32,768` | 27.46 ± 0.11 | **27.52 ± 0.09** | **1.00× (+0.2%)** |
| `F16` | `65,536` | 23.54 ± 0.07 | **24.24 ± 0.06** | **1.03× (+3.0%)** |
| `Q8_0` | `0` | 31.54 ± 0.05 | 30.01 ± 0.09 | 0.95× (-4.9%) |
| `Q8_0` | `8,192` | 30.41 ± 0.21 | 29.61 ± 0.13 | 0.97× (-2.6%) |
| `Q8_0` | `32,768` | 26.97 ± 0.10 | **27.42 ± 0.10** | **1.02× (+1.7%)** |
| `Q8_0` | `65,536` | 23.06 ± 0.08 | **24.81 ± 0.11** | **1.08× (+7.6%)** |
| `Q4_0` | `0` | 31.35 ± 0.02 | 30.14 ± 0.06 | 0.96× (-3.9%) |
| `Q4_0` | `8,192` | 30.07 ± 0.21 | 29.56 ± 0.16 | 0.98× (-1.7%) |
| `Q4_0` | `32,768` | 26.24 ± 0.09 | **27.25 ± 0.11** | **1.04× (+3.8%)** |
| `Q4_0` | `65,536` | 22.32 ± 0.07 | **24.68 ± 0.11** | **1.11× (+10.6%)** |

**Why quantised KV wins at long context.** The generalised `D=256` GQA-6 vector decode
kernel (`flash_attn_ext_vec_gqa`) loads each `Q8_0`/`Q4_0` KV row once across all six query
heads. At 64K, `Q8_0` (24.81 t/s) and `Q4_0` (24.68 t/s) both decode faster than `F16`
(24.24 t/s) while cutting KV VRAM by 2×–4×. Upstream decodes quantised KV slower than `F16`
(23.06 and 22.32 t/s vs 23.54 t/s).

### 2.3 End-to-end `llama-server` (PCIe `Q8_0` split compression and RTX 3070 MTP)

Measured through `/v1/chat/completions` with `prompt_n = 4871`, `max_tokens = 256`,
`temperature = 0`, `top_k = 1`, `seed = 42`, `cache_prompt = false`,
`enable_thinking = false`, 1 warmup + 3 timed runs, `Q8_0` KV:

| Configuration | Prompt eval (t/s) | Prefill vs upstream | Generation (t/s) | Draft acceptance |
| :--- | ---: | ---: | ---: | ---: |
| `llama.cpp` `b12721` (2× V100) | 756.89 ± 3.90 | 1.00× | 33.14 ± 0.01 | — |
| `qwen-cpp` `235aaeca5` (`--split-act-type q8_0`) | **856.54 ± 2.30** | **1.13× (+13.2%)** | 29.47 ± 0.01 | — |
| `llama.cpp` `b12721` + MTP (`CUDA2` RTX 3070) | 678.40 ± 6.39 | 1.00× | 48.80 ± 0.08 | 49.5% (456/921) |
| `qwen-cpp` `235aaeca5` + MTP (`--split-act-type q8_0`, `-ubd 1024`) | **726.11 ± 1.90** | **1.07× (+7.0%)** | 37.29 ± 0.04 | 51.7% (465/900) |

`qwen-cpp` ran with `sched copies = 2`, `pipeline_parallel = on` and zero runtime
`pipeline-parallel graph reallocation forced backend sync` warnings on the base server. The
MTP decode gap in this snapshot comes from the baseline: `qwen-cpp` `235aaeca5` predates the
current BeeLlama `v0.5.1` base, whose MTP scheduling and Volta decode work landed afterwards.
Prefill — the metric the fork targets on PCIe — leads in both configurations.

---

## Test environment and reproduction commands

- **GPUs:**
  - `CUDA0`, `CUDA1`: 2× NVIDIA Tesla V100-SXM2-16GB (`sm_70`, 16,242 MiB each, **PCIe 2.0 x1** under load)
  - `CUDA2`: NVIDIA GeForce RTX 3070 (`sm_86`, 8,191 MiB, PCIe 3.0 x8)
- **CPU / RAM:** AMD Ryzen 7 5800X (8C / 16T), 48 GB
- **OS / toolchain:** Windows 11; `qwen-cpp` built with CUDA 12.9 + MSVC 2022 + Ninja
  (`-DCMAKE_CUDA_ARCHITECTURES="70;86"`, Release); baseline is the official prebuilt
  `llama-b12721-bin-win-cuda-12.4-x64.zip`
- **Commits:** `qwen-cpp` `235aaeca5`; `ggml-org/llama.cpp` `79c69f4b0` (`b12721`)

```powershell
# Table 2.1 — prefill
$env:CUDA_VISIBLE_DEVICES = "0,1"
llama-bench -m Qwen3.8-27B-UD-Q4_K_XL.gguf -sm layer -ts 1.05/1 -ngl 99 -fa 1 -b 8192 -ub 1024 -ctk f16  -ctv f16  -p 512,2048,4096,8192 -n 0 -r 3
llama-bench -m Qwen3.8-27B-UD-Q4_K_XL.gguf -sm layer -ts 1.05/1 -ngl 99 -fa 1 -b 8192 -ub 1024 -ctk q8_0 -ctv q8_0 -p 512,2048,4096,8192 -n 0 -r 3

# Table 2.2 — long-context decode (repeat for f16, q8_0, q4_0)
llama-bench -m Qwen3.8-27B-UD-Q4_K_XL.gguf -sm layer -ts 1.05/1 -ngl 99 -fa 1 -b 8192 -ub 1024 -ctk q8_0 -ctv q8_0 -p 0 -n 64 -d 0,8192,32768,65536 -r 3

# Table 2.3 — end-to-end server with MTP on CUDA2
llama-server -m Qwen3.8-27B-UD-Q4_K_XL.gguf --device CUDA0,CUDA1 --split-mode layer --main-gpu 0 --tensor-split 1.05,1 `
  -c 32768 -b 8192 -ub 1024 -ctk q8_0 -ctv q8_0 -fa on --backend-sampling --split-act-type q8_0 `
  --model-draft mtp-Qwen3.8-27B-Q4_0.gguf --spec-type draft-mtp --spec-draft-device CUDA2 --spec-draft-ngl 99 `
  --spec-draft-n-max 3 --spec-draft-ubatch-size 1024 --spec-draft-backend-sampling --no-warmup
```

---

## 3. Qwen4-35B-A3B batch geometry (2026-12-08)

Same model, rig and flags as section 1, measured with `llama-bench` (no speculation).
Each row is 2 repetitions after one warmup; prompt processing in tok/s.

| `-b` | `-ub` | pp2048 | pp8192 | pp16384 | pp32768 |
| ---: | ----: | -----: | -----: | ------: | ------: |
| 4096 | 1024 | 1950.8 | 1983.3 | 1901.1 | 1760.4 |
| 4096 | 2048 | 1943.1 | 2074.3 | 2014.9 | 1867.6 |
| 8192 | 1024 | 1962.4 | 1987.4 | 1906.2 | 1761.4 |
| **8192** | **2048** | 1951.4 | **2078.0** | **2021.0** | **1868.4** |

- `-ub 2048` is worth **+4.8%** at 8K and **+6.1–6.3%** at 16–32K over `-ub 1024`.
- `-b` alone is neutral; `-ub 4096` regresses to ~1650 tok/s.
- Decode is unchanged (59.6 tok/s without speculation; 88–100 tok/s with MTP) and
  `--spec-draft-n-max 2` remains the optimum (4 and 6 are 20–33% slower).
- Kernel microbenchmarks, tensor-split and MoE-cuBLAS results, and the remaining
  QPN/grouped-GEMM path to larger gains: [Volta tuning notes](volta-tuning-notes.md).

---

## 4. Qwen4-35B-A3B `v0.1.5` lossless prefill optimizations (2026-12-09)

Measured on the same 2× Tesla V100-SXM2-16GB rig (`sm_70`, PCIe 2.0 ×1, driver 561.17,
CUDA 12.9, MSVC 2022) with `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` (+ shard 2),
comparing `b3cf96fa5` vs `59920b51c` (`v0.1.5`).

### 4.1 `llama-bench` (no speculation, `-b 8192 -ub 2048`, `-r 2`)

```powershell
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "0,1"
llama-bench.exe -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf `
  -sm layer -ts 1.12/1 -ngl 99 -fa 1 -b 8192 -ub 2048 -ctk f16 -ctv f16 `
  -ot per_layer_token_embd=CPU -lm none -lzm off -t 6 -p 2048,8192,16384,32768 -n 64 -r 2
```

| Test | `b3cf96fa5` (t/s) | `59920b51c` / `v0.1.5` (t/s) | Speedup |
| :--- | ---: | ---: | ---: |
| `pp2048` | 1,961.51 ± 17.43 | **2,761.49 ± 25.96** | **1.41× (+40.8%)** |
| `pp8192` | 2,093.30 ± 9.49 | **3,079.65 ± 28.70** | **1.47× (+47.1%)** |
| `pp16384` | 2,038.80 ± 4.75 | **3,068.41 ± 10.21** | **1.51× (+50.5%)** |
| `pp32768` | — | **2,899.48 ± 6.63** | — |
| `tg64` | 59.59 ± 0.07 | **60.58 ± 0.27** | **1.02× (+1.7%)** |

### 4.2 End-to-end `llama-server` (`--split-act-type q8_0` + MTP `n-max 2`)

```powershell
llama-server.exe -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf `
  -sm layer -ts 1.12/1 -ngl 99 -fa on -c 16384 -b 8192 -ub 2048 -ctk f16 -ctv f16 `
  -ot per_layer_token_embd=CPU --split-act-type q8_0 --backend-sampling `
  --spec-type draft-mtp --spec-draft-n-max 2 -t 6 --port 18099
```

Prompt: 7,711 tokens (`docs/beellama-features.md`), `n_predict = 128`, `temperature = 0`,
`seed = 42`, `cache_prompt = false`:

- Warm run 1: **2,492.35 t/s** prefill (3,093.9 ms) · **84.92 t/s** decode
- Warm run 2: **2,516.52 t/s** prefill (3,064.2 ms) · **84.54 t/s** decode

### 4.3 Verification (`59920b51c`)

- `test-backend-ops` on `CUDA0` (V100): `MUL_MAT_ID` (`q4_K`, `q5_K`, `q6_K`, `iq4_xs`) 110/110 OK, `SSM_CONV` 75/75 OK, `CPY` 300/300 OK.
- `llama-perplexity` (`-c 2048 -b 2048 -ub 2048 --chunks 4`, `docs/beellama-features.md` + `AGENTS.md`): `PPL = 12.6305 ± 0.5632`.
