# Gemma 4 inference and acceptance

Gemma 4 uses the official Hugging Face checkpoint configuration and weights.
The native engine runs BF16 with a static KV cache and one request per forward.

| Checkpoint | Text | Images | Audio | MetaX ranks |
| --- | --- | --- | --- | --- |
| E2B IT | Yes | Yes | Yes | 1 |
| E4B IT | Yes | Yes | Yes | 1 |
| 31B IT | Yes | Yes | | 2 for this validation |
| 26B-A4B IT | Yes | Yes | | 2 for expert parallel validation |

E-series checkpoints use PLE and can reuse KV projections across layers.
The 31B shards dense projections and the output vocabulary across TP ranks.
Row-parallel layers sum partial outputs and vocabulary shards are gathered in
rank order.
The 26B-A4B replicates its shared dense branch and partitions routed experts
across the two ranks. Expert routing, text RMSNorm, attention and the
final sum over expert slots use InfiniOps. Prefill and decode share the same
expert packing, GELU and projection path. The scheduler reads expert IDs to
group tokens by local expert. Routing weights and expert tensors stay on the
device.

## Reproduce the C550 build

Start from a clean checkout and a MACA Python environment with PyTorch, Transformers,
pybind11, CMake, xmake, Git, a C++17 compiler and ffmpeg. The submodules pin
InfiniCore `78bdc99`, InfiniRT `95996f3`, InfiniCCL `eed517b` and InfiniOps
`7ccd7827fd5e97620da134bd46ddc59c47c94e90`. Weights and evaluation assets
are external. Run from the InfiniLM repository root.

```bash
git submodule update --init third_party/json third_party/spdlog third_party/InfiniCore
git -C third_party/InfiniCore submodule update --init submodules/InfiniRT submodules/InfiniOps submodules/InfiniCCL
export INFINI_ROOT="$PWD/.build/gemma4-sdk" MACA_PATH=/opt/maca
export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$PWD/python/infinilm/_lib:$INFINI_ROOT/lib:$MACA_PATH/lib:$MACA_PATH/mxgpu_llvm/lib:${LD_LIBRARY_PATH:-}"
export INFINILM_GEMMA4=1 INFINILM_CXX11_ABI=1
bash test/models/gemma4/build_metax.sh
```

The script exports sources to a temporary build tree. It leaves submodule files
untouched. Use a fresh prefix to avoid loading an older ABI. For a manual
build, apply [the media patch](patches/infiniops-media-providers.patch)
and [the C++ interface patch](patches/infiniops-optional-cxx.patch)
to InfiniOps before configuring with
`"-DINFINIOPS_EXTRA_CXX_OPS=$(cat test/models/gemma4/optional_ops.txt)"`
(resolve this path from the InfiniLM checkout). The opt-in list adds public
C++ signatures for operators referenced by the full framework when the SDK
omits their providers. It leaves enabled providers intact. An unavailable
operator returns false from `CanMake` and rejects execution. The
[negative test](optional_ops_smoke.cpp) checks MetaX Topk on this SDK.
The A4B model uses the installed TopkSoftmax provider on C550.

On MACA, the media patch uses mcDNN for contiguous BF16/FP32 Cast and
Tanh, Clamp with tensor bounds, and division by a finite normal scalar
with a normal reciprocal. Scalar division multiplies by the reciprocal.
Negative zero can become positive zero. Softplus and unsupported scalar
variants retain the device pointwise implementation. Full FP32 Gemm uses
mcBLAS. RMSNorm uses the standard provider.

```bash
export CPLUS_INCLUDE_PATH="$INFINI_ROOT/include:$MACA_PATH/include:${CPLUS_INCLUDE_PATH:-}"
g++ -std=c++17 test/models/gemma4/optional_ops_smoke.cpp -L"$INFINI_ROOT/lib" -linfiniops -linfinirt -o /tmp/gemma4-check-optional
/tmp/gemma4-check-optional
xmake run test_gemma4_ascend_ops --metax-pointwise 0
xmake run test_gemma4_ascend_ops --metax-pointwise 1
```

## Standard server

Set `CHECKPOINT` to the checkpoint directory and `RANKS` to the count in
the table. Choose visible ranks with `CUDA_VISIBLE_DEVICES`. Launch the server
in the same environment. For CUDA, apply the same two Ops patches, select the
NVIDIA SDK and build with `INFINILM_GEMMA4=1`.

```bash
python -m infinilm.server.inference_server \
  --model "$CHECKPOINT" --device metax --dtype bfloat16 --tp "$RANKS" \
  --host 127.0.0.1 --port 18031 --max-batch-size 1 --max-cache-len 4352 \
  --disable-prefix-caching --temperature 0 --top-k 1
```

## Ascend E2B text, image and audio checks

Apply the following patches to InfiniOps at `7ccd7827fd5e97620da134bd46ddc59c47c94e90`.
Run this from the InfiniLM checkout with `INFINIOPS_SRC` set to the InfiniOps
source directory.

```bash
patch_dir="$PWD/test/models/gemma4/patches"
git -C "$INFINIOPS_SRC" apply "$patch_dir/infiniops-optional-cxx.patch"
for patch in gelu-tanh rms-norm vision audio topk; do
  git -C "$INFINIOPS_SRC" apply "$patch_dir/infiniops-ascend-$patch.patch"
done
```

Use the same `INFINIOPS_EXTRA_CXX_OPS` setting as above when configuring Ops.
The patches add CANN `Gelu` and `Tanh`, fix the auxiliary `RmsNorm` output
shape, add `Clamp` and batched `FullFp32` `Gemm`, and register the convolution,
normalization, activation and scalar division providers used by the audio tower.
Gemma submits text and visual attention products through the InfiniOps GEMM
interface.
Reconfigure InfiniOps with `WITH_ASCEND=ON` to generate the new registrations,
then build and install it into `INFINI_ROOT`.

Run the following from the InfiniLM checkout with CANN and the installed Infini
libraries on the library path. Set `E2B_CHECKPOINT` to the local E2B-it weights.

```bash
export INFINILM_GEMMA4_ASCEND=1
export INFINILM_CXX11_ABI=1
xmake f -y -m release
xmake build test_gemma4_ascend_ops
xmake run test_gemma4_ascend_ops
xmake build _infinilm
xmake install infinilm_runtime
xmake install _infinilm
export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
python examples/gemma4_text.py "$E2B_CHECKPOINT" \
  'Explain in one sentence why the sky looks blue.' \
  --device ascend --max-new-tokens 16 --show-token-ids
```

The operator test uses Ascend device 0 and compares BF16 outputs with host
formulas. It covers both GELU modes, padded in-place calls, and rank-2 and rank-3
RMS normalization. The model command exercises text prefill and greedy decode
on the same device.

Check the image operators before loading weights for an image prompt. The
GEMM test uses FP32 inputs whose small differences are lost at HF32 precision.

```bash
xmake run test_gemma4_ascend_ops --vision
python examples/gemma4_text.py "$E2B_CHECKPOINT" \
  'Describe the image in a short sentence.' \
  --device ascend --image "$IMAGE" --max-new-tokens 32 --show-token-ids
```

To compare tokens on two single-image cases and one two-image case, run the
reference first. The Ascend reference uses Transformers and `torch_npu` in a
separate process. The comparison saves both outputs before asserting equality.

```bash
for backend in reference native; do
  python test/models/gemma4/compare_media.py "$backend" \
    "$E2B_CHECKPOINT" "$RESULTS" --device ascend
done
```

Use a local WAV or MP3 for the audio checks. The operator test covers BF16
depthwise convolution with 1024 groups, stride-2 Conv2d, LayerNorm without
bias, and the audio activation and scalar-division operators.

```bash
xmake run test_gemma4_ascend_ops --audio
for backend in reference native; do
  python test/models/gemma4/compare_media.py "$backend" \
    "$E2B_CHECKPOINT" "$AUDIO_RESULTS" --device ascend --audio "$AUDIO"
done
```

The [910B2C validation record](validation/ascend-e2b-910b2c.json) includes
operator checks, official API outputs, token comparisons, and device operator
counts from `msprof`. The organizer scripts returned 18 of 20 text matches,
three image responses, and two audio responses. The single-image color
checks matched Transformers token for token. The two-image and audio
comparisons recorded token differences.

## Ascend 31B checks

Build InfiniCCL with Ascend and HCCL enabled and expose two Ascend devices
to the inference process. Use the same Ascend InfiniOps patches as above.
Run the RMSNorm checks for 31B's text and vision widths before loading weights.

```bash
xmake run test_gemma4_ascend_ops --31b

python -m infinilm.server.inference_server \
  --model "$CHECKPOINT" --device ascend --dtype bfloat16 --tp 2 \
  --host 127.0.0.1 --port 18031 --max-batch-size 1 --max-cache-len 4352 \
  --disable-prefix-caching --temperature 0 --top-k 1
```

Set `CHECKPOINT` to the local 31B-it weights. The acceptance wrapper below
selects the text and image suites from the checkpoint configuration. The
910B2C results linked above cover E2B.

## Acceptance

### Ascend 26B-A4B correctness

Use two visible Ascend devices, the Ascend InfiniOps SDK prepared above, and
InfiniCCL with HCCL enabled. The 26B-A4B checkpoint has text and image fixtures.
The Topk provider is included in the Ascend patch sequence above.

```bash
xmake run test_gemma4_ascend_ops --topk
```

The router uses InfiniOps TopkSoftmax where available. The device-only
composition casts the logits to FP32, selects the top logits with Topk and
normalizes the selected logits with Softmax. Only expert IDs go to the host
scheduler. Expert projections, activation, weighting and slot reconstruction
use InfiniOps. Each rank owns half the experts and contributes its slots
through InfiniCCL.

```bash
python -m infinilm.server.inference_server \
  --model "$A4B_CHECKPOINT" --device ascend --dtype bfloat16 --tp 2 \
  --host 127.0.0.1 --port 18031 --max-batch-size 1 --max-cache-len 4352 \
  --disable-prefix-caching --temperature 0 --top-k 1
```

With the server running, execute the official text and image checks in a
separate terminal:

```bash
python test/models/gemma4/run_official.py --package "$EVAL_PACKAGE" \
  --checkpoint "$A4B_CHECKPOINT" --api-url http://127.0.0.1:18031/v1 \
  --output-dir "$RESULTS/ascend-a4b"
```

For a strict per-layer routing comparison, stop the server to release both
devices and add `--device ascend` to the routing capture and verification
commands below. The verifier saves expert ID and weight differences, even
when ties or backend rounding cause the exact comparison to fail.

### General acceptance

Run the unmodified organizer scripts through the standard chat endpoint:

```bash
python test/models/gemma4/run_official.py --package "$EVAL_PACKAGE" \
  --checkpoint "$CHECKPOINT" --api-url http://127.0.0.1:18031/v1 \
  --output-dir "$RESULTS" --benchmark
```

The wrapper verifies media checksums and exercises text, all three images,
and both audio files when the checkpoint has an audio tower. The organizer
checks text against its expected substrings. Image and audio scripts record
outputs for comparison with the reference. A failed text check (including 18/20 on E2B) exits nonzero and skips benchmarking. The benchmark runs after API
correctness checks and records the organizer's end-to-end throughput.

To generate paired model-level output records, run each process serially
with the same checkpoint, assets, rank count and tokenizer:

```bash
for backend in reference native; do
  python test/models/gemma4/compare_official.py "$backend" \
    --checkpoint "$CHECKPOINT" --package "$EVAL_PACKAGE" --tp "$RANKS" \
    --output "$RESULTS/$backend.jsonl"
done
```

The records include the input ID hash, exact output token IDs and decoded
text, plus one separate multi-image regression. The short MoE prefill check
compares ordered expert IDs, weights and the first generated token:

```bash
for mode in capture verify; do
  python test/models/gemma4/compare_moe_routing.py "$mode" \
    --checkpoint "$MOE_CHECKPOINT" --directory "$RESULTS/moe-routing"
done
```

## Reference interfaces

| InfiniLM entry | Transformers reference | Contract |
| --- | --- | --- |
| `Gemma4MediaProcessor` | `processing_gemma4.Gemma4Processor.__call__` | Chat token IDs and CPU image patches or audio frames, with position IDs or frame masks passed to the native engine |
| `TextModel`, `Ops::attention` | `modeling_gemma4.Gemma4TextModel`, `Gemma4TextAttention.forward` | BF16 inputs, per-layer causal or sliding mask, GQA and layer-specific rotary geometry |
| `Ops::route`, `Ops::expert_slots` | `modeling_gemma4.Gemma4TextRouter.forward`, `Gemma4TextExperts.forward` | Ordered top-k `int64` expert IDs, FP32 routing weights and BF16 expert contributions |
| `merge_media` | `modeling_gemma4.Gemma4Model.forward` | Image and audio embeddings replace the corresponding text placeholders before the decoder |

The native API exposes inference only. It uses a static cache and receives
preprocessed media tensors from the model processor.

See the [operator contracts](interfaces.md) and the
[C550 results and known failures](validation/c550.md). The E2B text checker
and strict MoE comparison return nonzero on the documented cases.

## Direct performance and execution probes

Run one model at a time. Use a separate results directory per checkpoint.
The first command measures the engine with one warmup and three samples.
The second runs short probes only. For the two-rank tracer limitation see
the validation record. Use the organizer API scripts for end-to-end scores.

```bash
mkdir -p "$RESULTS"
python test/models/gemma4/bench_metax.py "$CHECKPOINT" "$EVAL_PACKAGE" \
  "$RESULTS/stages.json" --tp "$RANKS"
mcTracer -t api,stream --odname "$RESULTS/trace" \
  python test/models/gemma4/bench_metax.py "$CHECKPOINT" "$EVAL_PACKAGE" \
  "$RESULTS/device.json" --tp "$RANKS" --trace
```

---

## C550 验收记录

[验收配置](acceptance.json)包含 8 个必测组合和 2 个 MoE 组合。[实测记录](validation/c550.md)汇总了各模型的权重映射、正确性、性能和设备调用结果。

复测时请记录模型与处理器版本、子模块提交、输入摘要、设备型号和软件环境。固定输入后比对 Transformers 的贪心生成结果。每组性能测试完整预热 1 次，再正式运行 3 次，保留原始数据并报告中位数。
