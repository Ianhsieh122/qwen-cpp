# qwen-cpp

**Volta-tuned GGUF inference for Qwen4-35B-A3B and Qwen 3.5 / 3.8.**

A small performance fork of [Anbeeld's BeeLlama.cpp](https://github.com/Anbeeld/beellama.cpp), which tracks [ggml-org's llama.cpp](https://github.com/ggml-org/llama.cpp). The GGUF format, model loader, HTTP server and speculative-decoding runtime are upstream; this repository adds the kernels and scheduling that make these models fast on Volta, especially across PCIe.

| | |
| :--- | :--- |
| **Latest release** | [`v0.1.5`](https://github.com/Ianhsieh122/qwen-cpp/releases/latest) — Windows + Ubuntu CUDA 12.9 binaries (`sm_70`, `sm_86`), `SHA256SUMS.txt` |
| **Models** | **Qwen4-35B-A3B** (`qwen4exp`) · **Qwen 3.5 / 3.8 27B** (`qwen35`, `qwen38`) |
| **Engine base** | BeeLlama.cpp `v0.5.1` (llama.cpp `918fe468d`) · MIT |
| **Code state described** | `v0.1.5` (`59920b51c`) |

[Benchmarks](#benchmarks) · [Quick start](#quick-start) · [Build](#build) · [Run](#run) · [Flags](#flags-that-matter) · [Troubleshooting](#troubleshooting) · [Full benchmark detail](docs/benchmarks-v100.md)

---

## Start with Qwen4-35B-A3B

Qwen4-35B-A3B is a 35B Mixture-of-Experts with roughly **3B parameters active per token**, so each decode step reads a fraction of what a dense 27B must read. The fork carries Volta kernels for every stage this model stresses:

- `sm_70` QSA sparse FlashAttention and a key-stationary lightning indexer
- `m8n8k4` Tensor-Core MoE matmuls and Volta QPN NVFP4/FP8
- hyper-connection and MoE activation fusions, shared MTP sidecars

Everything else — Qwen 3.5/3.8 27B, KVarN KV compression, speculative decoding — still works; Qwen4 is simply the model this engine was tuned against.

---

## Benchmarks

**Up to 3.08K tok/s prefill (`llama-bench`) / 2.52K tok/s server prefill with MTP, and 60–85 tok/s decode** on 2× Tesla V100-SXM2-16GB joined by PCIe 2.0 ×1.

### Qwen4-35B-A3B on 2× V100 — `v0.1.5` (`59920b51c`)

`Qwen4-35B-A3B-UD-Q4_K_M`, 2× Tesla V100-SXM2-16GB (`sm_70`, PCIe 2.0 ×1), `-sm layer -ts 1.12/1 -ngl 99 -fa 1 -b 8192 -ub 2048 -ctk f16 -ctv f16 -ot per_layer_token_embd=CPU -t 6`, measured 2026-12-09 (`llama-bench`, `-r 2`, 100% lossless vs `b3cf96fa5`):

| Test | Pre-`v0.1.5` (`b3cf96fa5`) | **`v0.1.5` (`59920b51c`)** | Gain |
| :--- | ---: | ---: | ---: |
| `pp2048` | 1,961.5 t/s | **2,761.5 t/s** | **+40.8%** |
| `pp8192` | 2,093.3 t/s | **3,079.7 t/s** | **+47.1%** |
| `pp16384` | 2,038.8 t/s | **3,068.4 t/s** | **+50.5%** |
| `pp32768` | — | **2,899.5 t/s** | — |
| `tg64` (no MTP) | 59.6 t/s | **60.6 t/s** | **+1.7%** |
| Server 7.7K prompt + MTP (`--split-act-type q8_0`, `n-max 2`) | ~1,474–1,631 t/s (`v0.1.4`) | **2,492–2,517 t/s** (decode **84.5–84.9 t/s**) | **+54–70%** |

![Qwen4-35B-A3B throughput on 2× Tesla V100](docs/assets/bench-qwen4-v100.svg)

#### Earlier `v0.1.4` end-to-end chat-turn profile (`1cac971ea`)

| Workload | Prefill (t/s) | Decode (t/s) | Draft accepted |
| :--- | ---: | ---: | ---: |
| 316-token chat turn | 403 | **82.0** | 51% |
| ~4K prompt | 1,474 | 66.6 | 52% |
| ~16K prompt | 1,618 | 60.3 | 52% |
| ~32K prompt | 1,472 | **74.6** | 62% |
| ~56K prompt | 1,447 | 64.2 | 54% |
| ~56K prompt, prefix cached | — | 69.6 | 63% |
| ~56K prompt with tool schemas | 1,627 | 50.7 | 53% |
| 1K tokens generated at ~16K | 1,631 | 61.6 | 54% |

`Qwen4-35B-A3B-UD-Q4_K_M`, `-c 163840`, `--backend-sampling`, `--spec-type draft-mtp`, build `b14047-1cac971ea`, measured 2026-12-05 through `/v1/chat/completions` timings.

- The **first** request on a fresh server is cold (206 t/s prefill); the table shows warm figures.
- **Decode tracks draft acceptance, not context length** — that is why 32K is faster than 16K here.
- A cached-prefix row's prefill is the cost of the few re-processed tokens, not a 56K prefill.
- **Batch geometry:** `-ub 2048` adds +4.8% at 8K and +6.1–6.3% at 16–32K over
  `-ub 1024`; `-b` alone is neutral. Use 2048 when VRAM allows, 1024 at maximal context.
  `--spec-draft-n-max 2` remains optimal. Full data, kernel microbenchmarks and negative
  results: [Volta tuning notes](docs/volta-tuning-notes.md).

[Full table, caveats and methodology →](docs/benchmarks-v100.md)

To reproduce without prompt caching:

```bash
llama-bench -m Qwen4-35B-A3B-UD-Q4_K_M.gguf -sm layer -ts 1/1 -ngl 99 -fa 1 -b 8192 -ub 1024 \
  -ctk q8_0 -ctv q8_0 -p 512,2048,4096,8192 -n 0 -r 3 -ncmoe 16
```

### Qwen 3.5 / 3.8 27B vs official `llama.cpp`

Older snapshot (`qwen-cpp` `235aaeca5` vs upstream `b12721`), same 2× V100 rig:

| Workload | upstream (t/s) | qwen-cpp (t/s) | Gain |
| :--- | ---: | ---: | ---: |
| `pp2048`, F16 KV | 997 | **1,268** | **+27%** |
| `pp8192`, Q8_0 KV | 906 | **1,097** | **+21%** |
| 64K decode, Q4_0 KV | 22.3 | **24.7** | **+11%** |
| Server prefill, 4.9K prompt | 757 | **857** | **+13%** |

Optimisations listed under [What changed](#what-changed) landed **after** that commit, so current builds are not represented by these figures. In that same snapshot, MTP-assisted decode trailed upstream (37.3 vs 48.8 t/s) because it predates the current base's MTP scheduling work.

[Both prefill and long-context tables, plus exact commands →](docs/benchmarks-v100.md)

---

## Quick start

```powershell
# 1. Get a build: a release archive, or build from source below.
#    qwen-cpp-v0.1.5-bin-win-cuda-12.9-sm70_86-x64.zip
#    + cudart-qwen-cpp-bin-win-cuda-12.9-x64.zip only if CUDA 12.9 is not on PATH.

# 2. Confirm the build sees your GPUs (CUDA0, CUDA1, ...).
.\llama-bench.exe --list-devices

# 3. Serve Qwen4-35B-A3B on http://127.0.0.1:8080
.\llama-server.exe -m Qwen4-35B-A3B-Q4_K_M.gguf `
  --split-act-type q8_0 --backend-sampling --jinja `
  -ngl 99 -ncmoe 16 -c 32768 -b 8192 -ub 2048 -fa on -ctk q8_0 -ctv q8_0 `
  --host 127.0.0.1 --port 8080
```

Then open `http://127.0.0.1:8080` for the built-in Web UI, or `curl http://127.0.0.1:8080/health`.

`--jinja` selects the shipped Qwen4 chat template. `-ncmoe 16` keeps the first 16 layers' experts in host RAM — the lever that makes a 35B MoE fit without shrinking context.

---

## Requirements

- **GPU:** NVIDIA, compute capability 7.0+. Volta (`sm_70`, V100) is the tuning target; Ampere (`sm_86`) is also built by the release scripts. Other architectures build fine but run upstream kernels.
- **CUDA 12.9 (12.x).** Do **not** use 13.x — it drops `sm_70`.
- **Toolchain:** CMake ≥ 3.14 and a C++17 compiler (MSVC 2022 + Ninja on Windows, gcc/clang on Linux). Python 3.10+ only for conversion.
- **No NVLink needed.** Mixed, PCIe-only topologies are the design point.
- **Weights:** `Qwen4-35B-A3B-*.gguf` (~20 GB at 4-bit) with an optional `*-mtp.gguf` drafter, or `Qwen3.8-27B-UD-Q4_K_XL.gguf` (16.34 GiB) with `mtp-Qwen3.8-27B-Q4_0.gguf`.
- **Quant choice on Volta:** `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, NVFP4 and FP8 hit Volta `m8n8k4` Tensor-Core paths. `Q8_0` runs cuBLAS / standard CUDA paths.

If your checkpoint ships PLE embeddings as a separate shard, attach it with `--ple <shard.gguf>` (repeatable, any drive).

---

## Build

```powershell
# Windows: Volta + Ampere, run the test suite afterwards
powershell -File scripts/build-win-cuda-v100.ps1 -AllTests

# Package a release zip into release-packages/
powershell -File scripts/build-win-cuda-v100.ps1 -Package
```

Binaries land in `build-win-cuda-v100\bin\`. The script expects CUDA 12.9 at its default path and falls back to VS 2022's bundled Ninja; for any other toolkit use CMake:

```bash
cmake -B build -DGGML_CUDA=ON -DGGML_NATIVE=ON \
  -DCMAKE_CUDA_ARCHITECTURES="70;86" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Set `CMAKE_CUDA_ARCHITECTURES` to your own cards (`70` V100, `86` RTX 30xx, `70;86` mixed). The default build compiles 51 standard FlashAttention vector pairs and 15 KVarN pairs; `-DGGML_CUDA_FA_ALL_QUANTS=ON` expands to 196 and all 36, at a much longer compile. `-DGGML_CUDA_KVARN=OFF` skips KVarN entirely if you only use `f16`/`q8_0`/`q4_0` KV.

Other scripts: `scripts/build-win-cuda-sm_86.ps1`, `scripts/build-win-cuda-sm_86-default.ps1`, `scripts/build-win-vulkan.ps1`.

---

## Run

### Qwen4-35B-A3B across two V100s

```bash
llama-server -m Qwen4-35B-A3B-Q4_K_M.gguf \
  --device CUDA0,CUDA1 --split-mode layer --main-gpu 0 --tensor-split 1,1 \
  --split-act-type q8_0 --backend-sampling --jinja -ngl 99 \
  -c 65536 -b 8192 -ub 1024 -fa on -ctk q8_0 -ctv q8_0 \
  --host 0.0.0.0 --port 8080
```

`--split-act-type q8_0` compresses residual activations crossing the PCIe link and is the single biggest prefill win on a non-NVLink rig.

**Out of VRAM?** Move experts to host RAM instead of shrinking context: add `-ncmoe 16 --moe-cache-mib 1024` (first 16 layers' experts in RAM, hot experts cached on the GPU), or `-cmoe` for every expert layer.

**With an MTP drafter on a third card** (it borrows the target's embedding and output projection, so it is small):

```bash
llama-server -m Qwen4-35B-A3B-Q4_K_M.gguf \
  --device CUDA0,CUDA1 --split-mode layer --main-gpu 0 --tensor-split 1,1 \
  --split-act-type q8_0 --backend-sampling --jinja -ngl 99 \
  -c 65536 -b 8192 -ub 1024 -fa on -ctk q8_0 -ctv q8_0 -ncmoe 16 \
  --model-draft Qwen4-35B-A3B-mtp.gguf \
  --spec-type draft-mtp --spec-draft-device CUDA2 --spec-draft-ngl 99 \
  --spec-draft-n-max 3 --spec-draft-backend-sampling \
  --host 0.0.0.0 --port 8080
```

### Qwen 3.5 / 3.8 27B

```bash
# Two V100s over PCIe
llama-server -m Qwen3.8-27B-UD-Q4_K_XL.gguf \
  --device CUDA0,CUDA1 --split-mode layer --main-gpu 0 --tensor-split 1.05,1 \
  --split-act-type q8_0 --backend-sampling \
  -c 65536 -b 8192 -ub 1024 -ctk q8_0 -ctv q8_0 -fa on \
  --host 0.0.0.0 --port 8080

# MTP drafter on a third card: add
  --model-draft mtp-Qwen3.8-27B-Q4_0.gguf --spec-type draft-mtp \
  --spec-draft-device CUDA2 --spec-draft-ngl 99 --spec-draft-n-max 3 \
  --spec-draft-ubatch-size 1024 --spec-draft-backend-sampling

# Ultra-long context: replace the KV flags with
  -c 163840 --cache-type-k kvarn5 --cache-type-v kvarn4 --kv-tail-tokens 1024
```

### Call the API

Point Open WebUI, Continue, Cline or the OpenAI SDK at `http://127.0.0.1:8080/v1`:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Explain warp-level reductions in CUDA in 3 bullets."}],"temperature":0.2,"max_tokens":256}'
```

Prompt caching is transactional and on by default — pass `--no-cache-prompt` for clean benchmark runs. Realtime reasoning control lives at `POST /v1/chat/completions/control`, documented in [tools/server/README.md](tools/server/README.md).

---

## Flags that matter

| Flag | Value | Why |
| :--- | :--- | :--- |
| `--jinja` | *(flag)* | Uses the shipped Qwen4 chat template instead of the generic fallback. |
| `-ncmoe` / `-cmoe` | `16`, or all | Expert weights in host RAM — makes a 35B MoE fit without shrinking context. |
| `--moe-cache-mib` | `1024`–`2048` | GPU-side cache for CPU-resident experts; split like `-ts`. |
| `--split-act-type` | `q8_0` | ~3.8× smaller cross-GPU activations; measured **+13%** server prefill on PCIe 2.0 x1. |
| `-ctk` / `-ctv` | `q8_0` / `q4_0` | KV VRAM 2×–4× smaller **and** faster 64K decode on the 27B. |
| `-ctk` / `-ctv` | `kvarn2`–`kvarn8` | Variance-normalised KV quantisation; pair with `--kv-tail-tokens`. |
| `-b` / `-ub` | `8192` / `2048` | 2048-token ubatches add ~5% prefill at 8K and ~6% at 16–32K; drop to 1024 if VRAM is tight. |
| `--backend-sampling` | *(flag)* | Samples on the GPU instead of copying vocabulary logits over PCIe. |
| `--spec-draft-device` / `-ubd` | `CUDA2` / `1024` | Pins the drafter to its own GPU, with its own micro-batch. |

Allowed `--split-act-type` values: `none`, `f32`, `f16`, `bf16`, `q8_0`. Speculative types: `draft-simple`, `draft-eagle3`, `draft-mtp`, `draft-dflash`, `draft-dflash2`, `draft-dspark`, `draft-lilicorr`, `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`, `ngram-cache`. KV types: `f32`, `f16`, `bf16`, `f8_e4m3`, `q8_0`, `q4_0`, `q4_1`, `iq4_nl`, `q5_0`, `q5_1`, `q6_0`, `q6_1`, `q3_0`, `q3_1`, `q2_0`, `q2_1`, plus `kvarn2`–`kvarn8`.

---

## What changed

Releases ship binaries and are not tied to upstream build numbers. Full notes in [CHANGELOG.md](CHANGELOG.md).

| Version | Headline |
| :--- | :--- |
| [`v0.1.5`](https://github.com/Ianhsieh122/qwen-cpp/releases/tag/v0.1.5) | **+41–51% lossless Volta/multi-GPU prefill**: pipeline parallelism with host-resident PLE, fused dilated `SSM_CONV + SiLU` PLE conv1d, raw quantized `IQ4_NL`/`Q5_K` embedding uploads, on-GPU QSA `pool_mask`, Volta `m8n8k4` MoE MMQ inner-loop + 2-block/SM occupancy (`J <= 64`), plus lower-overhead Volta softmax/reduce/concat and async MTP draft decode |
| [`v0.1.4`](https://github.com/Ianhsieh122/qwen-cpp/releases/tag/v0.1.4) | **Qwen4-35B-A3B support**: QPN NVFP4/FP8, `m8n8k4` MoE MMQ, `sm_70` QSA sparse attention, lightning indexer, two-pass top-k, hyper-connection fusions |
| [`v0.1.3`](https://github.com/Ianhsieh122/qwen-cpp/releases/tag/v0.1.3) | Volta decode pass: MMVQ crossover, CUDA graph cache, shared `Q8_1` cache, GDN fixes |
| [`v0.1.2`](https://github.com/Ianhsieh122/qwen-cpp/releases/tag/v0.1.2) | Linux CUDA bundle actually published |
| [`v0.1.1`](https://github.com/Ianhsieh122/qwen-cpp/releases/tag/v0.1.1) | Volta small-T `D=256` attention, fused `RMS_NORM + MUL + IMROPE`, MTP window flags |
| [`v0.1.0`](https://github.com/Ianhsieh122/qwen-cpp/releases/tag/v0.1.0) | First fork release: Volta GDN Tensor Cores, GQA-6 vector decode, `--split-act-type` |

---

## Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Qwen4 answers in the wrong chat format | `--jinja` missing, generic fallback used | Add `--jinja`, or `--chat-template-file models/templates/Qwen4-35B-A3B.jinja` |
| 35B MoE won't fit in VRAM | All experts resident on GPUs | `-ncmoe N` or `-cmoe`, plus `--moe-cache-mib 1024` |
| Prefill crawls on two GPUs | Cross-GPU activation traffic | `--split-act-type q8_0`, `--split-mode layer`, explicit `-ts` |
| Decode much slower past ~32K | `f16` KV cache | `-ctk q8_0 -ctv q8_0` |
| `kvarn*` fails at context creation | Built with `-DGGML_CUDA_KVARN=OFF` or backend without KVarN | Rebuild with KVarN on, or fall back to `q8_0`/`q4_0` |
| Volta kernels missing at configure | CUDA 13.x, or `70` absent from `CMAKE_CUDA_ARCHITECTURES` | Use CUDA 12.x and include `70` |
| Startup hangs or slows with P2P | Peer-to-peer on a non-NVLink topology | Leave `GGML_CUDA_P2P` unset |
| Numbers differ from this README | Different GPU, PCIe topology, quant or build flags | Re-run the commands in [Benchmarks](#benchmarks) like for like |

---

## Repository map

| Path | Role |
| :--- | :--- |
| `ggml/src/ggml-cuda/mm-volta-qpn.cu` | Volta QPN NVFP4/FP8 matmuls for Qwen4 weights |
| `ggml/src/ggml-cuda/lightning-indexer.cu`, `top-k.cu` | Qwen4 indexer and two-pass coarse-histogram top-k |
| `ggml/src/ggml-cuda/fattn-sm70-small-t.cu` | Volta small-T attention over `F16`/`Q8_0`/`Q4_0` KV |
| `ggml/src/ggml-cuda/fattn-kvarn-dispatch.cu`, `kvarn.cu` | KVarN storage, materialisation and direct attention |
| `src/models/qwen4exp.cpp`, `src/models/qwen35.cpp` | Model graphs and fusion ordering |
| `models/templates/Qwen4-35B-A3B.jinja` | Chat template used by `--jinja` |
| `conversion/qwen4exp.py` | Qwen4 conversion, including MTP sidecar export |
| `tests/test-volta-qpn.cpp`, `tests/test-qwen4exp-*.py` | QPN kernels and Qwen4 QSA/MTP regressions |

Verification: `ctest --test-dir build --output-on-failure`. GPU performance is verified manually — the benchmark numbers are reproducible measurements, not CI-enforced invariants.

---

## Scope and limits

- **A tuning fork, not a rewrite.** Fork patches stay small and are rebased in phases onto new upstream.
- **CUDA on Volta is the tuned path.** CPU, Vulkan, Metal and SYCL come from upstream unchanged.
- **Binaries cover `sm_70` + `sm_86`, Windows and Ubuntu x64, CUDA 12.9.** Anything else builds from source.
- **Numbers are single-rig measurements.** Copy the commands, not the conclusions.
- **No model weights are distributed here.** Model licences are your responsibility.

## Documentation

- [Benchmark detail and reproduction](docs/benchmarks-v100.md)
- [Inherited engine features](docs/beellama-features.md) · [Argument reference](docs/beellama-args.md)
- [Speculative decoding](docs/speculative.md) · [INI presets](docs/preset.md) · [Multi-GPU notes](docs/multi-gpu.md)
- [Server documentation](tools/server/README.md) · [Build guide](docs/build.md)

## Credits

- **[Anbeeld / BeeLlama.cpp](https://github.com/Anbeeld/beellama.cpp)** — KVarN KV quantisation, KV precision tail, reasoning-loop guard, adaptive speculative decoding, transactional prompt caching.
- **[ggml-org / llama.cpp](https://github.com/ggml-org/llama.cpp)** — `ggml`, GGUF, backend infrastructure, model implementations and server.

## License

MIT — see [LICENSE](LICENSE). Copyright notices from the `ggml` authors and Anbeeld are preserved in full.
