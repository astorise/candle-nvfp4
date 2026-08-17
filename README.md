# candle-nvfp4

Load and run NVIDIA ModelOpt NVFP4 (W4A16) checkpoints with [Candle](https://github.com/huggingface/candle), on CPU, CUDA, or Metal.

NVFP4 packs weights as two E2M1 values per byte, with one E4M3 scale per
16-value block and a single tensor-wide scale on top. This crate detects that
layout in a `VarBuilder`, decodes it correctly, and picks a matching linear
layer — without requiring a Blackwell GPU.

## What this is not

The default path is a software dequantizer, not a fast NVFP4 GEMM. Blackwell's
FP4 tensor cores are not used. If raw throughput on Blackwell matters more
than portability, look at NVIDIA's own stack (TensorRT-LLM, CUTLASS) instead.
The `nvfp4-cuda` feature keeps the weight packed and device-resident, which
saves memory, but it still runs a plain CUDA kernel, not a tensor-core one.

## Execution paths

`auto_linear` inspects the tensor names at a `VarBuilder` path and picks one:

| Backing | Path | Where |
| --- | --- | --- |
| Dense | `candle_nn::Linear` | any device |
| Block-wise FP8 (e.g. DeepSeek-V3-style) | dequantized once at load | any device |
| Per-tensor FP8 (ModelOpt attention projections) | dequantized once at load | any device |
| NVFP4, default | `Nvfp4LinearPacked`: stays packed (~1x checkpoint size), decoded per block in `forward` | any device |
| NVFP4, `nvfp4-cuda` feature | `Nvfp4LinearCuda`: packed and device-resident | CUDA only |
| NVFP4, `force_dense_fallback` | dequantized once at load (~8x size) | any device |

A layer whose quantization tensors match none of these fails to load rather
than silently falling back to a dense read of quantized bytes.

## Usage

```rust
use candle_nvfp4::{auto_linear, Nvfp4Config};

let layer = auto_linear(in_dim, out_dim, has_bias, var_builder, Nvfp4Config::default())?;
let ys = layer.forward(&xs)?;
```

## Loading a checkpoint directory

`auto_linear` wires one projection given a `VarBuilder`. `ModelOptCheckpoint`
does the directory-level work above that — detecting a ModelOpt export,
resolving its safetensors shard(s), and parsing `config.json` — so consumers
stop reimplementing it per model:

```rust
use candle_nvfp4::modelopt_checkpoint::ModelOptCheckpoint;

let ckpt = ModelOptCheckpoint::open("path/to/checkpoint")?;
let cfg: MyModelConfig = ckpt.model_config()?;
// Safety: the shard files must outlive the returned VarBuilder unmodified.
let vb = unsafe { ckpt.var_builder(candle_core::DType::BF16, &device)? };
```

## Features

- `nvfp4-cuda` — enables the device-resident CUDA path via `candle-nvfp4-kernels`. Requires a CUDA toolchain to build.

## Checkpoint conventions

Both the ModelOpt export convention (packed weight under `.weight`, e.g.
`nvidia/Llama-3.3-70B-Instruct-FP4`) and the compressed-tensors convention
(`.weight_packed`, as used by llm-compressor / vLLM) are recognized.

## Why a separate crate

This started as part of a larger candle fork. NVFP4 checkpoint loading is not
in upstream candle, and the closest existing crates in the ecosystem
(`mistralrs-quant`, `float4`) cover GPTQ/AWQ/HQQ/FP8/BNB and MXFP4
respectively, not NVFP4 — so it's published on its own instead.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
