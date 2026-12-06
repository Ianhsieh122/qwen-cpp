# qwen-cpp

**A GGUF inference engine tuned for Qwen4-35B-A3B and Qwen 3.5 / 3.8, on NVIDIA Volta.**

`qwen-cpp` is a performance fork of [Anbeeld's BeeLlama.cpp](https://github.com/Anbeeld/beellama.cpp), which itself tracks [ggml-org's llama.cpp](https://github.com/ggml-org/llama.cpp). The GGUF format, model loader, HTTP server and speculative-decoding runtime come from upstream; this repository adds and tunes the kernels and scheduling that matter when you run these models on hardware upstream does not specialise for.

## What this fork is for

| Model | Shape | What `qwen-cpp` adds |
| :--- | :--- | :--- |
| **Qwen4-35B-A3B** (`qwen4exp`) | 35B total, ~3B active Mixture-of-Experts: Gated Delta Net hybrid trunk, hyper-connections, QSA sparse attention with a lightning indexer, PLE n-gram embeddings, shared MTP sidecars | Volta QPN NVFP4/FP8 and `m8n8k4` Tensor-Core MoE matmuls with `ncols_per_expert` J-tiling, `sm_70` QSA sparse FlashAttention, key-stationary pipeline lightning indexer, two-pass coarse-histogram top-k, hyper-connection and MoE fusions, plus host-RAM expert placement for the 35B weight set. **Ships in `v0.1.4`.** |
| **Qwen 3.5 / 3.8 27B** (`qwen35`, `qwen38`; aliases `qwen3.5`, `qwen3.8`) | Dense hybrid Gated Delta Net + GQA-6 (`D=256`) full attention | Tensor-Core GDN prefill, `D=256` GQA-6 FlashAttention for `F16`/`Q8_0`/`Q4_0` KV, `prmt`/`lop3` K-quant dequantisation, `sm_70` small-T attention and MMA routing. This is the configuration the published benchmark tables measure. |

Hardware it is tuned for: **Volta (`sm_70`, Tesla V100) first**, multi-GPU rigs joined by PCIe 2.0/3.0, and a dedicated secondary GPU for MTP / DFlash drafts. On other GPUs and backends you get upstream's kernels.

Why Qwen4-35B-A3B is the recommended starting point: only ~3B parameters are active per token, so each decode step touches a fraction of the weights a dense 27B must read, and the fork carries Volta-specific kernels for every stage that model stresses — its sparse attention, indexer, MoE matmuls and NVFP4/FP8 weights.

| | |
| :--- | :--- |
| **Latest release** | [`v0.1.4`](https://github.com/Ianhsieh122/qwen-cpp/releases/latest) — prebuilt Windows + Ubuntu binaries, CUDA 12.9, `sm_70` + `sm_86`, with `SHA256SUMS.txt` |
| **Models** | **Qwen4-35B-A3B** (`qwen4exp`) and **Qwen 3.5 / 3.8 27B** (`qwen35`, `qwen38`) |
| **Code state described** | `415f8723f` (2026-12-06), two commits past the `v0.1.4` tag |
| **Engine base** | BeeLlama.cpp `v0.5.1` (merges llama.cpp master `918fe468d`) |
| **License** | MIT |

[Quick start](#quick-start) · [Requirements](#requirements) · [Build](#build-from-source) · [Run](#run-the-server) · [Flags](#flags-cheat-sheet) · [Benchmarks](#benchmarks) · [What changed](#what-changed) · [Troubleshooting](#troubleshooting)

---

## Quick start

Three commands if you already have a CUDA 12.9 machine and a GGUF model.

```powershell
# 1. Get a build: download a release archive, or build from source (below).
#    qwen-cpp-v0.1.4-bin-win-cuda-12.9-sm70_86-x64.zip
#    + cudart-qwen-cpp-bin-win-cuda-12.9-x64.zip only if CUDA 12.9 is not on PATH.

# 2. Confirm the build sees your GPUs (CUDA0, CUDA1, ...).
.\llama-bench.exe --list-devices

# 3. Serve Qwen4-35B-A3B (MoE) on http://127.0.0.1:8080
.\llama-server.exe -m Qwen4-35B-A3B-Q4_K_M.gguf `
  -ngl 99 -ncmoe 16 -c 32768 -b 4096 -ub 1024 `
  -fa on -ctk q8_0 -ctv q8_0 --jinja `
  --backend-sampling --host 127.0.0.1 --port 8080
```

Then open `http://127.0.0.1:8080` for the built-in Web UI, or call it directly:

```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models
```

If you are on a **2× V100 PCIe rig**, want the **MTP drafter on a third GPU**, or want to serve the **Qwen 3.5 / 3.8 27B** instead, go to [Run the server](#run-the-server) — those profiles need extra flags to be fast.

---

## Requirements

### Hardware

- **NVIDIA GPU, compute capability 7.0 or newer.** Volta (`sm_70`, V100) is the primary tuning target; Ampere (`sm_86`, RTX 30xx) is also compiled by the release scripts. Newer architectures build fine but run upstream's kernels — the `sm_70` specialisations only apply to Volta.
- **VRAM.** Budget weights plus KV cache. The reference rig for the published benchmark tables is 2× Tesla V100-SXM2-16GB carrying a 27B `Q4_K_XL` target (16.34 GiB of weights) at 64K context with `q8_0` KV; KV size scales with context length and shrinks 2×–4× with `q8_0`/`q4_0` and further with `kvarn*`. For Qwen4-35B-A3B, VRAM is a throughput knob rather than a hard gate — expert weights can live in host RAM (`-ncmoe`, `-cmoe`) while the trunk stays on the GPUs.
- No NVLink is required. Mixed, NVLink-free topologies are the design point.

### Software

- **CUDA Toolkit 12.9 (12.x).** Do **not** use CUDA 13.x: it drops `sm_70` and the Volta kernels will not build or run.
- **CMake ≥ 3.14**, plus a C++17 compiler: **MSVC 2022 + Ninja** on Windows, **gcc/clang** on Linux.
- **Python 3.10+** only if you need model conversion or quantisation (`gguf-py`).

### Models

You need a GGUF target model, and optionally a matching draft GGUF for speculative decoding.

| Model | Target file | Weights | Draft | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B** (`qwen4exp`) | `Qwen4-35B-A3B-*.gguf` | roughly 20 GB at 4-bit, 24 GB at 5-bit | shared MTP sidecar or standalone `*-mtp.gguf` | MoE: expert weights can sit in host RAM, so VRAM is not a hard floor. On Volta prefer `Q5_K`, `Q6_K`, `IQ4_XS`, or NVFP4/FP8 — those are the formats with Tensor-Core paths. |
| **Qwen 3.5 / 3.8 27B** | `Qwen3.8-27B-UD-Q4_K_XL.gguf` | 16.34 GiB | `mtp-Qwen3.8-27B-Q4_0.gguf` (1.28 GiB) | Dense hybrid GDN + GQA-6 (`D=256`), 27.32B params. The benchmarked configuration. |

Community GGUF builds are published on [Hugging Face](https://huggingface.co/models?search=Qwen3.8+GGUF); pick a quantisation that fits your VRAM and use the matching draft file from the same publisher. Keep file names as-is — the launch commands below reference them.

Qwen4-35B-A3B's chat template ships with the repo as `models/templates/Qwen4-35B-A3B.jinja`. Start the server with `--jinja` so it is used instead of the generic fallback, or point `--chat-template-file` at it explicitly.

---

## Prebuilt binaries

Every tagged release builds and publishes:

| Asset | Contents |
| :--- | :--- |
| `qwen-cpp-v<ver>-bin-win-cuda-12.9-sm70_86-x64.zip` | Windows x64: `llama-server`, `llama-cli`, `llama-bench`, `llama-perplexity`, `test-backend-ops` + project DLLs |
| `qwen-cpp-v<ver>-bin-ubuntu-cuda-12.9-sm70_86-x64.zip` | Ubuntu 24.04 x64 binaries + shared libraries (CUDA 12.9 runtime must be on the host) |
| `cudart-qwen-cpp-bin-win-cuda-12.9-x64.zip` | Optional Windows CUDA 12.9 runtime DLLs (`cudart64_12`, `cublas64_12`, `cublasLt64_12`) |
| `SHA256SUMS.txt` | Checksums for all archives |

Archives are built for `sm_70` + `sm_86` only. On any other architecture, build from source and set `CMAKE_CUDA_ARCHITECTURES` to your own compute capabilities.

---

## Build from source

### Windows: one script

```powershell
# Volta + Ampere (default -CudaArch "70;86"), run the test suite afterwards
powershell -File scripts/build-win-cuda-v100.ps1 -AllTests

# Package a release zip into release-packages/
powershell -File scripts/build-win-cuda-v100.ps1 -Package
```

Binaries land in `build-win-cuda-v100\bin\`. Useful parameters: `-CudaArch` (default `"70;86"`), `-Parallel`, `-BuildName`, `-OutputDir`, `-SkipStage`, `-ConfigureOnly`. The script expects CUDA 12.9 at its default install path and falls back to VS 2022's bundled Ninja; for any other toolkit use the CMake route below.

Other Windows scripts in the repo: `scripts/build-win-cuda-sm_86.ps1` (sm_86 default quant matrix), `scripts/build-win-cuda-sm_86-default.ps1`, `scripts/build-win-vulkan.ps1`.

### Linux and other toolkits: CMake

```bash
# Linux with CUDA — set the architectures of your own GPUs
cmake -B build -DGGML_CUDA=ON -DGGML_NATIVE=ON \
  -DCMAKE_CUDA_ARCHITECTURES="70;86" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Windows (MSVC + CUDA)
cmake -B build -DGGML_CUDA=ON -DGGML_NATIVE=ON ^
  -DCMAKE_CUDA_ARCHITECTURES="70;86" -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel

# macOS (Metal) — no Volta kernels apply here
cmake -B build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Key binaries are `llama-server`, `llama-cli`, `llama-bench` and `llama-perplexity` under the build directory's `bin` folder.

### Build options that matter

| Option | Default | Effect |
| :--- | :--- | :--- |
| `-DGGML_CUDA_FA` | `ON` | Compile CUDA FlashAttention kernels. Turning it off removes the fast decode paths. |
| `-DGGML_CUDA_FA_QUANTS` | *(empty)* | Empty keeps the balanced pair matrix (**51** standard vector pairs, **15** KVarN fast-decode pairs). `all` or `type_K-type_V` selects explicitly. |
| `-DGGML_CUDA_FA_ALL_QUANTS` | `OFF` | Expands to the full matrix (**196** standard pairs, all **36** ordered KVarN bit pairs). Much longer compile, rarely needed. |
| `-DGGML_CUDA_KVARN` | `ON` | CUDA KVarN kernels. Disable for a much faster build if you only use `f16`/`q8_0`/`q4_0` KV. |
| `-DCMAKE_CUDA_ARCHITECTURES` | — | Always set it: `70` for V100, `86` for RTX 30xx, `70;86` for a mixed rig. |

Runtime environment variables you may care about: `GGML_CUDA_P2P` (opt-in peer-to-peer; leave unset on non-NVLink topologies), `GGML_CUDA_GRAPH_CHUNK_SIZE` (chunked CUDA graphs), `GGML_CUDA_CUBLAS_CACHE_SRC1` (cuBLAS `src1` F16 cache), `GGML_CUDA_GDN_VOLTA_MMA` (Volta GDN MMA path).

---

## Run the server

### Qwen4-35B-A3B (MoE)

The recommended model for this engine: 35B of experts with roughly 3B active per token, a Gated Delta Net trunk, QSA sparse attention, a lightning indexer and PLE n-gram embeddings. On a 2× V100 rig:

```bash
llama-server -m Qwen4-35B-A3B-Q4_K_M.gguf \
  --device CUDA0,CUDA1 --split-mode layer --main-gpu 0 --tensor-split 1,1 \
  --split-act-type q8_0 --backend-sampling --jinja -ngl 99 \
  -c 65536 -b 8192 -ub 1024 -fa on -ctk q8_0 -ctv q8_0 \
  --host 0.0.0.0 --port 8080
```

`--jinja` selects the shipped `Qwen4-35B-A3B` chat template. Unlike a dense model, running out of VRAM is not a reason to shrink context first — move expert weights to host RAM and let the GPUs keep the trunk and attention:

```bash
# Experts of the first 16 layers in host RAM, plus a 1 GiB GPU-side expert cache
llama-server -m Qwen4-35B-A3B-Q4_K_M.gguf \
  --device CUDA0,CUDA1 --split-mode layer --main-gpu 0 --tensor-split 1,1 \
  --split-act-type q8_0 --backend-sampling --jinja -ngl 99 \
  -c 65536 -b 8192 -ub 1024 -fa on -ctk q8_0 -ctv q8_0 \
  -ncmoe 16 --moe-cache-mib 1024 \
  --host 0.0.0.0 --port 8080

# Or park every expert in host RAM: `-cmoe` instead of `-ncmoe 16`
```

With an MTP sidecar the drafter is a single QSA block that borrows the target's embedding and output projection, so it is small enough to sit on a third card:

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

Drop `--spec-draft-device CUDA2` on a two-GPU machine to keep the drafter on the same devices as the target.

If your checkpoint ships its PLE embeddings as a separate GGUF shard, attach it with `--ple <shard.gguf>` (an alias of `--shard`, repeatable). Shard paths may live anywhere, including on a different drive, so the embedding table does not have to share a disk with the trunk.

### Qwen 3.5 and 3.8 27B

#### A. Single GPU

Smallest working server: OpenAI-compatible API plus the built-in Web UI on `http://127.0.0.1:8080`.

```bash
llama-server -m Qwen3.8-27B-UD-Q4_K_XL.gguf \
  -ngl 99 -c 32768 -b 4096 -ub 1024 \
  -fa on -ctk q8_0 -ctv q8_0 \
  --backend-sampling --host 127.0.0.1 --port 8080
```

#### B. Two V100s over PCIe

`--split-act-type q8_0` compresses the residual activations that cross the GPU boundary, which is the whole point on a PCIe 2.0/3.0 link. Without it, prefill stalls on transfers.

**Windows (PowerShell):**

```powershell
.\build-win-cuda-v100\bin\llama-server.exe `
  -m Qwen3.8-27B-UD-Q4_K_XL.gguf `
  --device CUDA0,CUDA1 --split-mode layer --main-gpu 0 --tensor-split 1.05,1 `
  --split-act-type q8_0 --backend-sampling `
  -c 65536 -b 8192 -ub 1024 -ctk q8_0 -ctv q8_0 -fa on `
  --host 0.0.0.0 --port 8080
```

**Linux (Bash):**

```bash
./build/bin/llama-server \
  -m Qwen3.8-27B-UD-Q4_K_XL.gguf \
  --device CUDA0,CUDA1 --split-mode layer --main-gpu 0 --tensor-split 1.05,1 \
  --split-act-type q8_0 --backend-sampling \
  -c 65536 -b 8192 -ub 1024 -ctk q8_0 -ctv q8_0 -fa on \
  --host 0.0.0.0 --port 8080
```

`--tensor-split 1.05,1` is what fits the 27B `Q4_K_XL` weights across two 16 GB cards with room for KV. Adjust the ratio if your model or context size differs — `llama-server` prints per-device VRAM on startup.

#### C. Target plus dedicated MTP draft GPU

Target model stays on `CUDA0,CUDA1`; the lightweight MTP drafter goes on `CUDA2` (e.g. RTX 3070) and never touches V100 VRAM:

```bash
llama-server -m Qwen3.8-27B-UD-Q4_K_XL.gguf \
  --device CUDA0,CUDA1 --split-mode layer --main-gpu 0 --tensor-split 1.05,1 \
  --split-act-type q8_0 --backend-sampling \
  -c 65536 -b 8192 -ub 1024 -ctk q8_0 -ctv q8_0 -fa on \
  --model-draft mtp-Qwen3.8-27B-Q4_0.gguf \
  --spec-type draft-mtp --spec-draft-device CUDA2 --spec-draft-ngl 99 \
  --spec-draft-n-max 3 --spec-draft-ubatch-size 1024 --spec-draft-backend-sampling \
  --host 0.0.0.0 --port 8080
```

The draft micro-batch (`--spec-draft-ubatch-size` / `-ubd`) is independent of the target's `-ub`, so you can size it for the small GPU. `--spec-draft-window`, `--spec-mtp-defer-prompt` and `--spec-mtp-context-lookup` are further MTP knobs.

#### D. Ultra-long context: KVarN plus precision tail

Keep the bulk of the KV cache compressed but the most recent tokens at full precision — they are merged in a single FlashAttention softmax, so there is no separate tail pass:

```bash
llama-server -m Qwen3.8-27B-UD-Q4_K_XL.gguf \
  --device CUDA0,CUDA1 --split-mode layer --tensor-split 1.05,1 \
  --split-act-type q8_0 --backend-sampling \
  -c 163840 -b 8192 -ub 1024 -fa on \
  --cache-type-k kvarn5 --cache-type-v kvarn4 --kv-tail-tokens 1024 \
  --host 0.0.0.0 --port 8080
```

### Call the API

Point **Open WebUI**, **Continue**, **Cline**, **Cursor** or the OpenAI SDK at `http://127.0.0.1:8080/v1`, or test with `curl`:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Explain warp-level reductions in CUDA in 3 bullet points."}],
    "temperature": 0.2,
    "max_tokens": 256
  }'
```

The `model` field is free-form — a server with one model loaded answers whatever name you send; pass `-a`/`--alias` to fix it.

Prompt caching is transactional and on by default — pass `--no-cache-prompt` for clean benchmark runs, and raise `-c` for long agent sessions. The realtime reasoning-control endpoint `POST /v1/chat/completions/control` is documented in [tools/server/README.md](tools/server/README.md).

---

## Flags cheat sheet

| Flag | Recommended value | Why |
| :--- | :--- | :--- |
| `--jinja` | *(flag)* | Enables the shipped Qwen4-35B-A3B chat template instead of the generic fallback. |
| `-ncmoe` / `-cmoe` | `-ncmoe 16`, or `-cmoe` for all | Puts MoE expert weights (first N layers, or every layer) in host RAM — the lever that makes a 35B MoE fit without shrinking context. |
| `--moe-cache-mib` | `1024`–`2048` | Keeps a GPU-side cache of the CPU-resident experts; split across GPUs like `-ts`. |
| `--ple` / `--shard` | `<shard.gguf>` | Attaches extra GGUF shards (the Qwen4/Qwen3.5 PLE embedding tables); repeatable, and paths may sit on another drive. |
| `--split-act-type` | `q8_0` | Compresses cross-GPU residual activations (~3.8× smaller) on PCIe 2.0/3.0. Measured **+13.2%** server prefill on a PCIe 2.0 x1 link. Allowed: `none, f32, f16, bf16, q8_0`. |
| `-ctk` / `-ctv` | `q8_0` or `q4_0` | Cuts KV VRAM 2×–4× **and** speeds up 64K decode on Qwen 3.5/3.8 (`D=256`, GQA-6). |
| `-ctk` / `-ctv` | `kvarn2` … `kvarn8` | Variance-normalised KV quantisation; combine with `--kv-tail-tokens` for the last tokens at full precision. |
| `-b` / `-ub` | `8192` / `1024` | Keeps the Volta Tensor-Core prefill saturated while fitting 16 GB cards. |
| `-fa on` | — | Required for the `sm_70` attention, GQA vector decode and KVarN paths. |
| `--backend-sampling` | — | Samples on the GPU instead of copying full-vocabulary logits back over PCIe every token. |
| `--split-mode layer` + `-ts` | `1.05,1` for 2× 16 GB | Least-surprising multi-GPU layout: whole layers per device, no partial splits. |
| `--spec-draft-device` | `CUDA2` | Pins the MTP/DFlash drafter to a separate GPU so it costs the target cards no VRAM. |
| `--spec-draft-ubatch-size` | `-ubd 1024` | Independent draft micro-batch, sized for the drafter's GPU, not the target's. |
| `--spec-draft-n-max` | `3` | Draft tokens per step; higher costs more verification work per accepted token. |

---

## Benchmarks

All numbers below were measured on one rig, with one model, against official `ggml-org/llama.cpp`.

- **Model:** `Qwen3.8-27B-UD-Q4_K_XL.gguf` (16.34 GiB, 27.32B params, hybrid GDN + GQA-6 `D=256`)
- **Hardware:** 2× Tesla V100-SXM2-16GB (`sm_70`, PCIe 2.0 x1) and, for MTP rows, an RTX 3070 on `CUDA2`
- **Comparison:** `qwen-cpp` `235aaeca5` vs official prebuilt `llama.cpp` `b12721` (`79c69f4b0`)

> **Provenance.** These tables were measured at `235aaeca5`. Every optimisation listed in [What changed](#what-changed) landed **after** that commit and is **not** included in these numbers. Re-run the commands at the bottom of this section on your own hardware before quoting any figure — accelerator performance on one rig does not transfer.

> **Qwen4-35B-A3B is not in these tables yet.** They measure the 27B dense model. Qwen4's Volta kernels shipped in `v0.1.4` and have not been published as a side-by-side comparison, so no speedup is claimed for it — the command to produce one is the same `llama-bench` line pointed at the Qwen4 GGUF:
>
> ```bash
> llama-bench -m Qwen4-35B-A3B-Q4_K_M.gguf -sm layer -ts 1/1 -ngl 99 -fa 1 -b 8192 -ub 1024 \
>   -ncmoe 16 -ctk q8_0 -ctv q8_0 -p 512,2048,4096,8192 -n 0 -r 3
> llama-bench -m Qwen4-35B-A3B-Q4_K_M.gguf -sm layer -ts 1/1 -ngl 99 -fa 1 -b 8192 -ub 1024 \
>   -ncmoe 16 -ctk q8_0 -ctv q8_0 -p 0 -n 64 -d 0,8192,32768,65536 -r 3
> ```

### Headline highlights

| Workload | `llama.cpp` `b12721` | `qwen-cpp` `235aaeca5` | Gain |
| :--- | ---: | ---: | ---: |
| **Prompt prefill (`pp2048`, F16 KV)** | 996.89 t/s | **1268.40 t/s** | **+27.2% (1.27×)** |
| **Long prompt prefill (`pp8192`, F16 / Q8_0 KV)** | 920.55 / 905.58 t/s | **1115.48 / 1097.25 t/s** | **+21.2% (1.21×)** |
| **64K context decode (`tg64`, Q4_0 KV)** | 22.32 t/s | **24.68 t/s** | **+10.6% (1.11×)** |
| **64K context decode (`tg64`, Q8_0 KV)** | 23.06 t/s | **24.81 t/s** | **+7.6% (1.08×)** |
| **End-to-end server prefill (4.9K prompt, `--split-act-type q8_0`)** | 756.89 t/s | **856.54 t/s** | **+13.2% (1.13×)** |

### 1. Prompt prefill (`llama-bench` and end-to-end server)

![Prompt prefill throughput on 2x V100](docs/assets/bench-prefill-v100.png)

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

### 2. Long-context token generation (`0` → `64K` tokens)

![Long-context decode scaling on 2x V100](docs/assets/bench-long-context-v100.png)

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

> **Why quantised KV wins at long context.** `qwen-cpp`'s generalised `D=256` GQA-6 vector decode kernel (`flash_attn_ext_vec_gqa`) loads each `Q8_0`/`Q4_0` KV row once across all six query heads. At 64K, `Q8_0` (24.81 t/s) and `Q4_0` (24.68 t/s) both decode **faster** than `F16` (24.24 t/s) while cutting KV VRAM by 2×–4×. Upstream decodes quantised KV slower than `F16` (23.06 and 22.32 t/s vs 23.54 t/s).

### 3. End-to-end `llama-server` (PCIe `Q8_0` split compression and RTX 3070 MTP)

Measured through `/v1/chat/completions` with `prompt_n = 4871`, `max_tokens = 256`, `temperature = 0`, `top_k = 1`, `seed = 42`, `cache_prompt = false`, `enable_thinking = false`, 1 warmup + 3 timed runs, `Q8_0` KV:

| Configuration | Prompt eval (t/s) | Prefill vs upstream | Generation (t/s) | Draft acceptance |
| :--- | ---: | ---: | ---: | ---: |
| `llama.cpp` `b12721` (2× V100) | 756.89 ± 3.90 | 1.00× | 33.14 ± 0.01 | — |
| `qwen-cpp` `235aaeca5` (`--split-act-type q8_0`) | **856.54 ± 2.30** | **1.13× (+13.2%)** | 29.47 ± 0.01 | — |
| `llama.cpp` `b12721` + MTP (`CUDA2` RTX 3070) | 678.40 ± 6.39 | 1.00× | 48.80 ± 0.08 | 49.5% (456/921) |
| `qwen-cpp` `235aaeca5` + MTP (`--split-act-type q8_0`, `-ubd 1024`) | **726.11 ± 1.90** | **1.07× (+7.0%)** | 37.29 ± 0.04 | 51.7% (465/900) |

> `qwen-cpp` ran with `sched copies = 2`, `pipeline_parallel = on` and zero runtime `pipeline-parallel graph reallocation forced backend sync` warnings on the base server. The MTP decode gap in this snapshot comes from the comparison baseline: `qwen-cpp` `235aaeca5` predates the current BeeLlama `v0.5.1` base, whose MTP scheduling and Volta decode work landed afterwards. Prefill — the metric this fork targets on PCIe — leads in both configurations.

<details>
<summary>Test environment and exact reproduction commands</summary>

- **GPUs:**
  - `CUDA0`, `CUDA1`: 2× NVIDIA Tesla V100-SXM2-16GB (`sm_70`, 16,242 MiB each, **PCIe 2.0 x1** under load)
  - `CUDA2`: NVIDIA GeForce RTX 3070 (`sm_86`, 8,191 MiB, PCIe 3.0 x8)
- **CPU / RAM:** AMD Ryzen 7 5800X (8C / 16T), 48 GB
- **OS / toolchain:** Windows 11; `qwen-cpp` built with CUDA 12.9 + MSVC 2022 + Ninja (`-DCMAKE_CUDA_ARCHITECTURES="70;86"`, Release); baseline is the official prebuilt `llama-b12721-bin-win-cuda-12.4-x64.zip`
- **Commits:** `qwen-cpp` `235aaeca5`; `ggml-org/llama.cpp` `79c69f4b0` (`b12721`)

```powershell
# Table 1 — prefill
$env:CUDA_VISIBLE_DEVICES = "0,1"
llama-bench -m Qwen3.8-27B-UD-Q4_K_XL.gguf -sm layer -ts 1.05/1 -ngl 99 -fa 1 -b 8192 -ub 1024 -ctk f16  -ctv f16  -p 512,2048,4096,8192 -n 0 -r 3
llama-bench -m Qwen3.8-27B-UD-Q4_K_XL.gguf -sm layer -ts 1.05/1 -ngl 99 -fa 1 -b 8192 -ub 1024 -ctk q8_0 -ctv q8_0 -p 512,2048,4096,8192 -n 0 -r 3

# Table 2 — long-context decode (repeat for f16, q8_0, q4_0)
llama-bench -m Qwen3.8-27B-UD-Q4_K_XL.gguf -sm layer -ts 1.05/1 -ngl 99 -fa 1 -b 8192 -ub 1024 -ctk q8_0 -ctv q8_0 -p 0 -n 64 -d 0,8192,32768,65536 -r 3

# Table 3 — end-to-end server with MTP on CUDA2
llama-server -m Qwen3.8-27B-UD-Q4_K_XL.gguf --device CUDA0,CUDA1 --split-mode layer --main-gpu 0 --tensor-split 1.05,1 `
  -c 32768 -b 8192 -ub 1024 -ctk q8_0 -ctv q8_0 -fa on --backend-sampling --split-act-type q8_0 `
  --model-draft mtp-Qwen3.8-27B-Q4_0.gguf --spec-type draft-mtp --spec-draft-device CUDA2 --spec-draft-ngl 99 `
  --spec-draft-n-max 3 --spec-draft-ubatch-size 1024 --spec-draft-backend-sampling --no-warmup
```

</details>

---

## What changed

`qwen-cpp` tags a release when the Volta/PCIe/MTP surface is coherent enough to ship. Releases ship binaries; they are not tied to upstream's build numbers.

| Version | Tagged commit | Headline |
| :--- | :--- | :--- |
| [`v0.1.4`](https://github.com/Ianhsieh122/qwen-cpp/releases/tag/v0.1.4) | `1cac971ea` | **Qwen4-35B-A3B support lands.** `qwen4exp` model graph, tokenizer, parser and chat template restored, with Volta QPN NVFP4/FP8 and `m8n8k4` Tensor-Core MoE matmuls, `sm_70` QSA sparse FlashAttention, key-stationary lightning indexer, two-pass coarse-histogram top-k, hyper-connection and MoE fusions, and a BF16 → FP16 cuBLAS path. Packaging additionally verifies generated Web UI assets. |
| [`v0.1.3`](https://github.com/Ianhsieh122/qwen-cpp/releases/tag/v0.1.3) | `5dde3b417` | Volta decode pass: MMVQ batch crossover raised to 7 for `Q4_K`/`Q5_K`, multi-shape CUDA graph cache (24-graph LRU), shared `Q8_1` MMVQ cache, GDN barrier/solve work and a small-T attention active-flag race fix. Plus the qwen35 correctness pass (duplicate `out_ids` gather removed, `pp_final` reserve scoped). |
| [`v0.1.2`](https://github.com/Ianhsieh122/qwen-cpp/releases/tag/v0.1.2) | `8049ce9e8` | Linux CUDA bundle is actually published (previously built and discarded) |
| [`v0.1.1`](https://github.com/Ianhsieh122/qwen-cpp/releases/tag/v0.1.1) | `9e7b17ce6` | Volta small-T `D=256` FlashAttention for `F16`/`Q8_0`/`Q4_0` KV; fused `RMS_NORM + MUL + IMROPE`; MTP window/defer/context-lookup flags |
| [`v0.1.0`](https://github.com/Ianhsieh122/qwen-cpp/releases/tag/v0.1.0) | `fee51500c` | First fork release: Volta GDN Tensor Cores, GQA-6 vector decode, `--split-act-type`, MTP hidden-state staging |

**On `main` since `v0.1.4`** — two commits, neither released yet:

- **Volta decode overhead:** `<=8`-column softmax, `sumrows` and `reduce_rows` kernels; `concat` `nb[3]` and `getrows` stride fixes; a `top-k` compile cap; `fattn-mma-f16` `nbatch_combine` 128 → 64 for the 256/256 T=32 config (keeps two blocks per SM on V100); and only token-batch dimensions hashed into the compute-op graph-cache key.
- **Sparse attention:** QSA routing no longer hijacks `F16`/`F16` sparse selection — that path previously degraded deep-context sparse decode into dense KV reads. GQA moves to `MMA_F16` when query tokens × GQA exceeds 16.
- **MTP scheduling:** single-ubatch MTP draft decode stays asynchronous; `llama_get_embeddings_nextn_f16()` is skipped on device-row and small-batch staging paths that do not use it; recurrence-aware rollback lets an MTP draft context rewind without snapshots.
- **Qwen4-35B-A3B MTP:** trunk residual normalised with one RMS over the whole `hc*n_embd` width, `eh_proj` as a single `[2*n_embd, hc*n_tokens]` matmul, and the constant lightning-indexer weight fill built per QSA layer instead of one shared node copied across backends.

The 27B benchmark tables above predate all of this, and Qwen4-35B-A3B has no published table yet.

---

## Formats, KV cache and speculative types

Architecture strings the loader accepts for the two tuned families: `qwen4exp` (Qwen4-35B-A3B) and `qwen35` / `qwen38` (Qwen 3.5 / 3.8, also spelled `qwen3.5`, `qwen3.8`). Every other llama.cpp architecture loads and runs as upstream, without fork-specific tuning.

Weight formats with Volta paths: `Q5_K`, `Q6_K` and `IQ4_XS` reach the `m8n8k4` Tensor-Core MMQ kernels; NVFP4 and FP8 (including block-scaled FP8 checkpoints) go through the QPN kernels. Plain `Q4_K`/`Q8_0` weights run the standard CUDA paths.

KV cache types accepted by `-ctk`/`-ctv`: `f32`, `f16`, `bf16`, `f8_e4m3`, `q8_0`, `q4_0`, `q4_1`, `iq4_nl`, `q5_0`, `q5_1`, `q6_0`, `q6_1`, `q3_0`, `q3_1`, `q2_0`, `q2_1`, plus the KVarN types `kvarn2`, `kvarn3`, `kvarn4`, `kvarn5`, `kvarn6`, `kvarn8`.

Speculative decoding types (`--spec-type`): `draft-simple`, `draft-eagle3`, `draft-mtp`, `draft-dflash`, `draft-dflash2`, `draft-dspark`, `draft-lilicorr`, `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`, `ngram-cache`.

---

## Verification and tests

```bash
# Unit and regression tests from a completed build
ctest --test-dir build --output-on-failure
```

Repo-specific harnesses (they start a real `llama-server` and need a GPU, a model and a free port):

```bash
# Speculative decoding acceptance and generation rate
python scripts/test_speculative_27b.py -m <target.gguf> -md <mtp-draft.gguf> --server-bin <llama-server>

# q3kl server benchmark against a baseline
python scripts/benchmark_qwen38_27b_q3kl.py -m <target.gguf> --server-bin <llama-server>

# Windows release packaging sanity (PE imports/exports), one or more archives
python scripts/verify-windows-package.py <package.zip> --verbose

# Compare the CUDA objects of two builds kernel by kernel
python scripts/verify-cuda-binary-equivalence.py <baseline-dir> <refactored-dir> --cuobjdump <path-to-cuobjdump>
```

The two inference harnesses default to the author's paths — always pass `-m`, `-md` and `--server-bin`, or set `TARGET_MODEL` / `DRAFT_MODEL` / `MODEL_PATH` / `LLAMA_SERVER_BIN`. CI covers static + CPU tests plus Linux and Windows `sm_70;86` CUDA builds; **GPU speedups are verified manually**, so treat the benchmark tables as reproducible measurements rather than CI-enforced invariants.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
| :--- | :--- | :--- |
| `Unsupported cache type: <name>` | Typo, or a cache type this build does not know | Use a name from [Formats, KV cache and speculative types](#formats-kv-cache-and-speculative-types). |
| `kvarn*` KV types fail when the context is created | Built with `-DGGML_CUDA_KVARN=OFF`, or a backend with no KVarN path | Rebuild with KVarN enabled (the default) on CUDA or Vulkan, or fall back to `q8_0`/`q4_0`. |
| Qwen4-35B-A3B answers in the wrong chat format | Server started without `--jinja`, so the generic fallback template is used | Add `--jinja`, or point `--chat-template-file` at `models/templates/Qwen4-35B-A3B.jinja`. |
| The 35B MoE target does not fit in VRAM | All experts resident on the GPUs | Move experts to host RAM with `-ncmoe N` (first N layers) or `-cmoe` (all), and add `--moe-cache-mib 1024` to keep hot experts on the GPU. |
| `invalid --split-act-type value` | Typo | Allowed values: `none`, `f32`, `f16`, `bf16`, `q8_0`. |
| Out of memory while loading | Too many layers, too much context, or `f16` KV at 64K+ | Lower `-ngl` or `-c`; switch `-ctk`/`-ctv` to `q8_0`/`q4_0`; check the per-device VRAM table the server prints. |
| Prefill crawls on 2 GPUs | Cross-GPU activation traffic | Add `--split-act-type q8_0`, use `--split-mode layer` with an explicit `-ts`. |
| Startup hangs or a run gets slower with P2P enabled | Peer-to-peer on a non-NVLink topology | `GGML_CUDA_P2P` is opt-in — leave it unset unless your boards support it. |
| Decode much slower past ~32K context | `f16` KV cache | `-ctk q8_0 -ctv q8_0`; the GQA-6 vector kernel is faster than `f16` at depth. |
| Volta kernels missing at configure time | CUDA 13.x, or wrong `CMAKE_CUDA_ARCHITECTURES` | Use CUDA 12.x and include `70` in the architecture list. |
| MTP drafter ignored | Draft device index wrong, or a sharded draft without `--spec-type` | Check `--list-devices`; pass `--spec-type draft-mtp` explicitly for sharded drafts. |
| Benchmark numbers differ from this README | Different GPU, PCIe topology, model quant or build flags | Re-run the commands in [Benchmarks](#benchmarks) and compare like for like. |

---

## Repository map

Where the fork's own code lives, if you want to read or patch a hot path:

| Path | Role |
| :--- | :--- |
| `ggml/src/ggml-cuda/fattn-sm70-small-t.cu` / `.cuh` | Volta `m8n8k4` small-T attention consuming `F16`/`Q8_0`/`Q4_0` KV directly |
| `ggml/src/ggml-cuda/mm-volta-qpn.cu` / `.cuh` | Volta QPN NVFP4/FP8 matmul kernels for Qwen4 weights |
| `ggml/src/ggml-cuda/lightning-indexer.cu`, `top-k.cu` | Qwen4 sparse-attention indexer and the two-pass coarse-histogram top-k |
| `ggml/src/ggml-cuda/dsv4-hc.cu`, `fusion.cu` | Hyper-connection handling plus GDN and MoE activation fusions |
| `ggml/src/ggml-cuda/fattn-kvarn-dispatch.cu`, `kvarn.cu` | KVarN storage, materialisation and direct attention dispatch |
| `ggml/src/ggml-cuda/mmvq.cu`, `dequantize.cuh` | Multi-column MMVQ and `prmt`/`lop3` K-quant dequantisation |
| `ggml/src/ggml-cuda/softmax.cu`, `sumrows.cu`, `concat.cu`, `getrows.cu`, `rope.cu` | Volta decode-overhead trims and fused norm/rope |
| `src/models/qwen4exp.cpp`, `src/models/qwen35.cpp` | Qwen4-35B-A3B and Qwen 3.5/3.8 graph construction, fusion ordering |
| `models/templates/Qwen4-35B-A3B.jinja` | The Qwen4-35B-A3B chat template used by `--jinja` |
| `conversion/qwen4exp.py` | Qwen4 checkpoint conversion, including MTP sidecar export |
| `src/llama-kvarn.cpp` | KVarN descriptors, presets and validation |
| `tools/server/server-loop-guard.cpp`, `server-adaptive-dm.h` | Reasoning-loop detection, profit-only adaptive draft controller |
| `tests/test-volta-qpn.cpp`, `tests/test-qwen4exp-*.py` | QPN kernel tests and Qwen4 QSA/MTP conversion regressions |
| `scripts/build-win-cuda-v100.ps1` | The Windows `sm_70;86` build and packaging script |

`docs/` covers the inherited engine surface: `beellama-features.md`, `beellama-args.md`, `preset.md`, `speculative.md`, `multi-gpu.md`.

---

## Scope and limits

What this repository is, stated plainly so nobody has to guess:

- **A tuning fork, not a rewrite.** Upstream llama.cpp owns the format, loader, server and speculative runtime. Fork patches are kept small and rebased in phases (see `phase1-rebase-v0.5.1` and `phase2-volta-decode-opts`).
- **CUDA on Volta is the tuned path.** CPU, Vulkan, Metal and SYCL come from upstream unchanged; they are not performance-tuned here and are not in the benchmark tables.
- **Prebuilt binaries cover `sm_70` + `sm_86`, Windows and Ubuntu x64, CUDA 12.9 only.** Anything else builds from source.
- **Numbers are single-rig measurements.** One model, one quant, one commit, one PCIe topology. Copy the commands, not the conclusions.
- **Qwen4-35B-A3B is supported and Volta-tuned, but not yet benchmarked here.** Its kernels — QPN NVFP4/FP8, lightning indexer, `sm_70` QSA sparse attention, MoE MMQ — ship in `v0.1.4` and are covered by `tests/test-volta-qpn.cpp`, `tests/test-qwen4exp-mtp-conversion.py` and `tests/test-qwen4exp-qsa-kvarn-static.py`. There is no published side-by-side table for it yet, so no speedup is claimed for it in this README.
- **No model weights are distributed here.** Model licenses are your responsibility.

## Documentation

- [Inherited engine features](docs/beellama-features.md)
- [Argument reference](docs/beellama-args.md)
- [Build guide](docs/build.md)
- [Server documentation](tools/server/README.md)
- [Speculative decoding](docs/speculative.md)
- [INI presets](docs/preset.md)
- [Multi-GPU notes](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)

## Credits

`qwen-cpp` builds directly on the work of:

- **[Anbeeld / BeeLlama.cpp](https://github.com/Anbeeld/beellama.cpp)** — KVarN KV-cache quantisation, KV precision tail, low-bit KV formats, reasoning-loop guard, adaptive speculative decoding and transactional prompt caching.
- **[ggml-org / llama.cpp](https://github.com/ggml-org/llama.cpp)** — the `ggml` tensor library, GGUF format, backend infrastructure, model implementations and server architecture.

## License

Licensed under the **MIT License** — see [LICENSE](LICENSE). Copyright notices from the `ggml` authors and Anbeeld are preserved in full.
