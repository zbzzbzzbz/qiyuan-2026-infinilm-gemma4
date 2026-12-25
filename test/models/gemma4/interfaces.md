# Gemma 4 reference contracts

The reference is Transformers 5.24.1, under
`src/transformers/models/gemma4/`. The classes below refer to
`modeling_gemma4.py` unless another path is shown. InfiniLM code lives in
`csrc/models/gemma4/`. The native model uses batch size one, unpadded
INT64 token IDs, a static cache, BF16 weights and greedy inference in the
acceptance suite. An input can contain multiple images.

## Model and operator mapping

| InfiniLM entry and Ops calls | Reference function | Input and output | Semantics and limits |
| --- | --- | --- | --- |
| `python/infinilm/processors/gemma4_processor.py` · `Gemma4MediaProcessor` | `processing_gemma4.py` · `Gemma4Processor.__call__`, `apply_chat_template` | Chat messages, images and waveforms to INT64 IDs [1,S], patch or frame tensors [B,N,D] and positions or masks | Preserve message order. Processor runs on the host. Images use RGB. Decode and resample audio to the extractor rate. Reject video and multiple simultaneous requests. |
| `checkpoint.cpp`, `media_checkpoint.cpp`, `TextModel` | `Gemma4ForConditionalGeneration`, `Gemma4TextModel` | Safetensors keyed by module name, BF16 weights stored at full or local width | Tied output vocabulary. KV consumer layers reuse the last producer of their own attention type. Filter unused consumer K/V tensors from E-series exports. Reject unknown keys. |
| `text_cuda.cxx` · `embed`, `norm`, PLE · Embedding, RmsNorm, Gemm, Gelu, Mul | `Gemma4TextModel.forward`, `Gemma4RMSNorm.forward`, `Gemma4TextDecoderLayer.forward` | INT64 [1,S] to BF16 [1,S,H]. PLE lookup width L×P for L layers of width P. Norm preserves shape. | Scale lookup using a BF16-rounded coefficient. Normalize over the last dimension with model epsilon. PLE requires one rank. |
| `rotary`, `attention` · Mul, Add, Copy, Tril, Triu, Gemm, Softmax | `Gemma4TextAttention.forward`, `apply_rotary_pos_emb` | Per-head Q [S,Q,D], cached K and V [T,K,D], scores [Q,S,T], output BF16 [S,Q×D] after layout conversion | Use configured rotation fraction and cross-half pairs. Causal and sliding masks follow layer type. Image blocks can attend within a block. Single-token sliding decode includes the current position. Reject invalid cache continuation. |
| `projection.hpp`, `point` · Gemm, Gelu, Mul | `Gemma4TextMLP.forward`, `Gemma4VisionMLP.forward`, PyTorch `torch.nn.functional.linear` | BF16 [...,I] and [O,I] to [...,O]. Gate and up have the same intermediate width. | Apply tanh-approximate GELU to gate and multiply by up. Input-sharded projections reduce partial sums. |
| `vision_cuda.cxx`, `native_media.hpp` · Gemm, RmsNorm, Cast, Softmax, Embedding | `Gemma4VisionPatchEmbedder.forward`, `Gemma4VisionAttention.forward`, `Gemma4VisionPooler.forward` | BF16 patch vectors [B,N,P], INT64 positions [B,N,2] to compacted visual tokens [M,Dv] | Use 2D positions, padding mask and pooling. Media FP32 products request FullFp32. In Ops, MetaX forwards this precision contract to mcBLAS. |
| `audio_cuda.cxx` · Conv2d, Conv1d, LayerNorm, Relu, Silu, Sigmoid | `Gemma4AudioSubSampleConvProjectionLayer.forward`, `Gemma4AudioLightConv1d.forward`, `Gemma4AudioCausalConv1d` | BF16 features [B,T,F], INT64 frame-valid mask [B,T] to valid audio rows [M,Da] | Two stride-2 2D convolutions, last-axis normalization without bias, explicit causal padding and depthwise 1D convolution with groups equal to channels. |
| `native_media.hpp` · Clamp, Cast, Div, Tanh, Softplus | `Gemma4ClippableLinear.forward`, `Gemma4AudioAttention.forward`, `Gemma4AudioFeedForward.forward` | Contiguous BF16/FP32 tensors, scalar bounds or divisor. Shape unchanged. Cast changes dtype. Softplus takes per-dimension scale [D]. | Clip before and after projection. Softplus uses beta 1 and threshold 20. Softcap computes cap × tanh(x / cap). mcDNN division multiplies by reciprocal, rounding can differ. Cast may change the sign of zero. |
| `media_cuda.cxx` · `merge_media`, Copy | `Gemma4Model.forward` | BF16 projected tokens [M,H] and placeholders to BF16 [1,S,H] | Replace placeholder rows during prefill only. Reject missing media, mismatched metadata, shapes, dtypes or device. |
| `route` · TopkSoftmax or Cast, Topk, Softmax | `Gemma4TextRouter.forward`, PyTorch `torch.topk` | BF16 hidden rows [S,2816], logits [S,128] to INT64 IDs and FP32 weights [S,8] | HF applies FP32 softmax before selection and renormalizes. The split path selects logits and normalizes them over the selected set. Finite precision and tie order can differ. Multiply by per-expert scale. |
| `expert_slots`, `combine_experts` · Embedding, Gemm, Gelu, Mul, Add, InfiniCCL AllReduce | `Gemma4TextExperts.forward`, `Gemma4TextDecoderLayer.forward` | Gate/up [128,1408,2816], down [128,2816,704]. Weighted slots [S,8,2816] to BF16 [S,2816]. | Two ranks own 64 experts each. IDs are copied to host for scheduling. Device gathers inputs, applies experts, restores rows and sums contributions. Shared MLP is replicated once per rank per layer. |
| `TextModel` output head · Gemm, AllGather, Tanh | `Gemma4ForCausalLM.forward` | BF16 last hidden row [1,H] to vocabulary logits [1,V] | Dense TP gathers vocabulary shards in rank order. Apply configured logit softcap. Native generation exposes token IDs rather than training loss. |

## Backend changes and failure behavior

The API for an operator without an installed provider can be exposed at SDK
build time. This only adds C++ call signatures. Provider availability is still
checked by InfiniOps. The model asks `TopkSoftmax::CanMake` before selecting
its implementation. A failed execution propagates an error.

* `patches/infiniops-media-providers.patch` changes the CUDA-family provider
  files under `src/native/cuda/`. MetaX uses mcDNN for the common pointwise
  contracts above, with a device kernel for Softplus. NVIDIA still uses
  pointwise kernels for Clamp, Div, Tanh and Softplus.
* `patches/infiniops-ascend-*.patch` adds or fixes CANN calls under
  `src/native/ascend/ops/`. RmsNorm requires a reciprocal-standard-deviation
  output with last dimension one. The Topk provider uses aclnnTopk. These
  providers require independent validation on Ascend after any SDK update.
* Host work includes tokenization, media decoding, position and mask table
  construction, expert ID grouping and optional diagnostic dumps. Inference
  activations and route weights stay on the device during normal execution.
  `GEMMA_MOE_CAPTURE` copies tensors for diagnosis. Leave it unset for timing.
