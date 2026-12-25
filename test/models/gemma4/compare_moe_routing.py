"""Verify expert routing against Transformers on a fixed short prefill."""

import argparse
import json
import os
from pathlib import Path

import torch
from infinilm.processors.gemma4_processor import Gemma4MediaProcessor

PROMPT = "What is 2 + 2? Reply with just the number."


def capture(args, processor):
    from infinilm import _core as core
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import GenerationConfig, InferEngine
    from infinilm.modeling_utils import load_model_state_dict_by_file

    if args.directory.exists():
        raise FileExistsError("Use a new directory for the router capture")
    args.directory.mkdir(parents=True)
    model = InferEngine(
        str(args.checkpoint),
        device=core.device(args.device),
        distributed_config=DistConfig(tp_device_ids=[0, 1]),
        cache_config=StaticKVCacheConfig(1, 256),
    )
    load_model_state_dict_by_file(model, str(args.checkpoint), dtype=model.dtype)
    batch = processor.prepare(PROMPT)
    ids, media = processor.native_inputs(batch)
    os.environ["GEMMA_MOE_CAPTURE"] = str(args.directory.resolve())
    try:
        output = [
            int(token.to_numpy()[0])
            for token in model.generate(
                ids, GenerationConfig(max_new_tokens=1, temperature=0, top_k=1), **media
            )
        ]
    finally:
        del os.environ["GEMMA_MOE_CAPTURE"]
    (args.directory / "native.json").write_text(
        json.dumps(
            {"input_tokens": batch.input_ids[0].tolist(), "output_tokens": output}
        ),
        encoding="utf-8",
    )


def verify(args, processor):
    from transformers import Gemma4ForConditionalGeneration

    tensor_device = "npu" if args.device == "ascend" else "cuda"
    model = Gemma4ForConditionalGeneration.from_pretrained(
        args.checkpoint,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        experts_implementation="eager",
        device_map="balanced",
        max_memory={0: "48GiB", 1: "48GiB"},
        local_files_only=True,
    ).eval()
    if any(parameter.device.type != tensor_device for parameter in model.parameters()):
        raise RuntimeError("Reference model was offloaded from the accelerator")
    batch = processor.prepare(PROMPT).to(f"{tensor_device}:0")
    native = json.loads((args.directory / "native.json").read_text(encoding="utf-8"))
    if batch.input_ids[0].tolist() != native["input_tokens"]:
        raise RuntimeError(
            "The reference and native prompts do not have the same input IDs"
        )

    rows = []
    top_k = model.config.text_config.top_k_experts

    def compare(layer, result, directory):
        scores, weights, ids = result
        expected_ids = ids.cpu().reshape(-1, top_k)
        expected_weights = weights.cpu().reshape(-1, top_k)
        actual_ids = read_capture(directory, layer, "ids", torch.int64, top_k)
        actual_weights = read_capture(directory, layer, "weights", torch.float32, top_k)
        if (
            actual_ids.shape != expected_ids.shape
            or actual_weights.shape != expected_weights.shape
        ):
            raise RuntimeError(f"Router output shape mismatch at layer {layer}")
        # Equal probabilities can give a different slot order in different Topk
        # providers. Check shared expert IDs and compare weights by ID as well.
        common = actual_ids.unsqueeze(-1) == expected_ids.unsqueeze(-2)
        weight_errors = (
            actual_weights.unsqueeze(-1) - expected_weights.unsqueeze(-2)
        ).abs()
        aligned_errors = weight_errors[common]
        scores = scores.cpu().reshape(actual_ids.shape[0], -1)
        cutoff = scores.gather(1, expected_ids).amin(dim=1, keepdim=True)
        selected_scores = scores.gather(1, actual_ids)
        return {
            "id_matches": int((expected_ids == actual_ids).sum()),
            "weight_matches": int((expected_weights == actual_weights).sum()),
            "slots": actual_ids.numel(),
            "max_weight_error": float((expected_weights - actual_weights).abs().max()),
            "shared_experts": int(common.any(dim=-1).sum()),
            "below_reference_cutoff": int((selected_scores < cutoff).sum()),
            "max_score_gap_to_cutoff": float(
                (cutoff - selected_scores).clamp_min(0).max()
            ),
            "max_aligned_weight_error": float(aligned_errors.max())
            if aligned_errors.numel()
            else None,
        }

    def read_capture(directory, layer, name, dtype, columns):
        data = (directory / f"{layer}.{name}").read_bytes()
        return torch.frombuffer(bytearray(data), dtype=dtype).reshape(-1, columns)

    def register_hook(router, layer):
        def record(_module, _args, output):
            rows.append({"layer": layer, **compare(layer, output, args.directory)})

        return router.register_forward_hook(record)

    layers = model.model.language_model.layers
    hooks = [register_hook(layer.router, i) for i, layer in enumerate(layers)]
    try:
        with torch.inference_mode():
            output = model(**batch, use_cache=False, logits_to_keep=1)
    finally:
        for hook in hooks:
            hook.remove()
    # Compare the router itself separately from earlier model layers.
    hidden_size = model.config.text_config.hidden_size

    @torch.inference_mode()
    def replay_routes(directory):
        replay = []
        for i, layer in enumerate(layers):
            inputs = read_capture(directory, i, "input", torch.bfloat16, hidden_size)
            inputs = inputs.to(layer.router.scale.device)
            replay.append({"layer": i, **compare(i, layer.router(inputs), directory)})
        return replay

    replay = replay_routes(args.directory)
    reference_token = int(output.logits[0, -1].argmax())
    report = {
        "layers": rows,
        "same_input_replay": replay,
        "native": native["output_tokens"],
        "reference": reference_token,
    }
    if args.baseline_directory is not None:
        baseline = json.loads(
            (args.baseline_directory / "native.json").read_text(encoding="utf-8")
        )
        if baseline["input_tokens"] != native["input_tokens"]:
            raise RuntimeError("The baseline and candidate use different input IDs")
        report["baseline_same_input_replay"] = replay_routes(args.baseline_directory)
    (args.directory / "comparison.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    if (
        len(rows) != len(layers)
        or any(
            row["id_matches"] != row["slots"] or row["weight_matches"] != row["slots"]
            for row in rows + replay
        )
        or native["output_tokens"] != [reference_token]
    ):
        raise SystemExit("MoE routing differs from the reference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["capture", "verify"])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--baseline-directory", type=Path)
    parser.add_argument("--device", choices=["metax", "ascend"], default="metax")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.device == "ascend":
        import torch_npu  # noqa: F401

        devices = torch.npu.device_count()
    else:
        devices = torch.cuda.device_count()
    if devices != 2:
        raise RuntimeError(
            "The MoE routing check requires exactly two visible accelerator devices"
        )
    processor = Gemma4MediaProcessor(args.checkpoint)
    (capture if args.mode == "capture" else verify)(args, processor)


if __name__ == "__main__":
    main()
