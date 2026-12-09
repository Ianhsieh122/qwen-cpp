# Volta tuning notes — Qwen4-35B-A3B on 2× V100

Measured 2026-12-08 on the reference rig. This note records what actually changes
throughput on `sm_70`, what does not, and where the remaining headroom is.

## Rig and method

- 2× Tesla V100-SXM2-16GB (`sm_70`), **PCIe 2.0 ×1** host link, no active NVLink,
  layer split (`--split-mode layer`, `-ts 1.12,1`).
- `Qwen4-35B-A3B-UD-Q4_K_M` (35.2 GB, 56.4 B params, 8/256 experts active),
  `per_layer_token_embd` on the CPU, F16 KV, `-fa on`, CUDA 12.9, MSVC 2022.
- `llama-bench` with identical flags across rows; each row is 2 repetitions after
  one warmup. Numbers are prompt-processing throughput in tok/s.

## Batch geometry is the only confirmed prefill win

| `-b` | `-ub` | pp2048 | pp8192 | pp16384 | pp32768 |
| ---: | ----: | -----: | -----: | ------: | ------: |
| 4096 | 1024 | 1950.8 | 1983.3 | 1901.1 | 1760.4 |
| 4096 | 2048 | 1943.1 | 2074.3 | 2014.9 | 1867.6 |
| 8192 | 1024 | 1962.4 | 1987.4 | 1906.2 | 1761.4 |
| **8192** | **2048** | 1951.4 | **2078.0** | **2021.0** | **1868.4** |

Relative to the current server profile (`-b 4096 -ub 1024`):

- pp2048: ±0% (noise)
- pp8192: **+4.8%**
- pp16384: **+6.3%**
- pp32768: **+6.1%**

`-b` alone is neutral; the gain comes from processing 2048-token ubatches. `-ub 4096`
regresses (1650 tok/s at pp8192/16384) from shared-memory/occupancy pressure, and
`-ub 512`/`128` are much worse (1770/1150 tok/s). 2048 is the sweet spot for this
model on 16 GB cards. It costs activation memory; keep `-c` headroom or drop back to
1024 when the context must be maximal.

Decode is insensitive to `-b`/`-ub` (59.6 tok/s without speculation, 88–100 tok/s
with MTP across all tested geometries).

### The server-level gain is larger

Measured through `/v1/chat/completions` on an already-running server, 1474-token
prompt, MTP `n-max 2`, 192 generated tokens, greedy:

| config | prompt tok/s (rep1 / rep2) | decode tok/s |
| :--- | ---: | ---: |
| `-b 4096 -ub 1024` | 895 / 1039 | 87.1 / 87.8 |
| **`-b 8192 -ub 2048`** | 1195 / **1349** | 88.8 / 88.4 |
| `-b 8192 -ub 2048 -ubd 64` | 1161 / 1287 | 88.5 / 87.6 |
| `-b 8192 -ub 2048 -ubd 8` | 1040 / 1160 | 89.2 / 89.1 |

Warm prompt processing improves **~30%**; decode is flat. The larger server gain than
the `llama-bench` table above comes from amortizing the MTP prompt catch-up and graph
work over 2048-token ubatches. Keep `--spec-draft-n-ubatch 0` (inherit): smaller draft
ubatches trade ~14% prompt throughput for <1% decode.

Caveat: this was measured at `-c 32768`. At the 200K-context server profile the
activation headroom is smaller; drop back to `-ub 1024` if context creation runs out
of VRAM.

## Speculative depth: 2 is already optimal

Same 1474-token prompt, greedy, 192 generated tokens, MTP draft:

| `--spec-draft-n-max` | decode tok/s | draft accepted | mean output/round |
| ---: | ---: | ---: | ---: |
| 2 | **90.1** | 58% | 2.16 |
| 4 | 72.2 | 32% | 2.31 |
| 6 | 60.6 | 22% | 2.30 |

Each extra draft step costs ~3.5–4 ms while accepted length barely moves, so a wider
window is strictly worse here. The start script's `-n-max 2` is correct.

## Why decode does not scale: kernel microbenchmarks

`test-backend-ops perf` on one V100, Q5_K, `MUL_MAT_ID` (MoE) vs dense `MUL_MAT`:

| kernel | shape | TFLOPS |
| :--- | :--- | ---: |
| `MUL_MAT_ID` (MoE) | n=1 | 1.20 |
| `MUL_MAT_ID` (MoE) | n=512 | 14.0–16.9 |
| `MUL_MAT` (dense) | n=512 | **49–54** |

MoE expert matmuls are 3–4× less efficient than dense matmuls at the same batch size.
The cause is expert fragmentation: the MMQ tile width `J` is capped by tokens per
expert (`T × 8 / 256`), so at `T = 512…2048` each tile covers only 16–64 tokens and
re-reads the expert panel 4–8× more often than a dense tile covers its weight. The
kernel is also bound by the 4-bit unpack + dp4a work on Volta; the tile height/tile
count experiments (`I = 128 → 64`, `J` scaling) did not move the number, confirming
bandwidth/traffic rather than block occupancy is the limit.

This is where the remaining >40% lives: a QPN-style panel-layout tensor-core GEMM for
Q4_K/Q5_K/Q6_K experts (the machinery already exists for NVFP4/FP8 in
`mm-volta-qpn.cu`), or a GPU-side token grouping + grouped GEMM so each expert's
tokens are processed with dense-tile geometry.

## Negative results (do not repeat)

- **Tensor split** (`-sm tensor`): loads for `qwen4exp` once the architecture guard is
  relaxed, but the PCIe ×1 all-reduce dominates: pp2048 493 tok/s, decode 34.3 tok/s
  vs 1983/59.6 for layer split. The guard is justified; left disabled.
- **FlashAttention V-tile** `(256,256,64)` `nbatch_V2 64 → 128`: +0.2–0.4% at
  2K–16K, within noise. The fork's Volta table is already tuned for this shape.
- **MoE dequant + cuBLAS fallback** at prefill batches: 662–758 tok/s vs 1983–2088.
  Per-expert dequantization and host-sorted dispatch cost far more than the MMQ
  kernel; the host sync also breaks graph capture.
- **`-ub 4096`**: 1650 tok/s, a 21% regression from occupancy/shared-memory pressure.
- **Deeper MTP** (above): 20–33% slower.

## Reproduce

```powershell
# prefill matrix
llama-bench -m Qwen4-35B-A3B-UD-Q4_K_M.gguf -sm layer -ts 1.12/1 -ngl 99 -fa on `
  -b 4096,8192 -ub 1024,2048 -ctk f16 -ctv f16 -ot per_layer_token_embd=CPU `
  -lm none -lzm off -t 6 -p 2048,8192,16384,32768 -n 0 -r 2

# decode without speculation
llama-bench -m Qwen4-35B-A3B-UD-Q4_K_M.gguf -sm layer -ts 1.12/1 -ngl 99 -fa on `
  -b 4096 -ub 1024 -ctk f16 -ctv f16 -ot per_layer_token_embd=CPU `
  -lm none -lzm off -t 6 -p 0 -n 64 -r 3
```
