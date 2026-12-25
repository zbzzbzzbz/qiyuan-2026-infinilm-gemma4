"""Compare fixed Gemma 4 generations with a separate Transformers process."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from infinilm.processors.gemma4_processor import Gemma4MediaProcessor


def fixtures(assets, audio_enabled):
    with (assets / "text_prompts.json").open(encoding="utf-8") as source:
        for item in json.load(source)["prompts"]:
            yield item, (), (), 256
    with (assets / "media_manifest.json").open(encoding="utf-8") as source:
        media = json.load(source)
    for item in media["images"]:
        yield item, (assets.parent / item["path"],), (), 128
    if audio_enabled:
        for item in media["audios"]:
            yield item, (), (assets.parent / item["path"],), 128
    if len(media["images"]) > 1:
        images = tuple(assets.parent / item["path"] for item in media["images"][:2])
        yield (
            {"id": "two-images", "prompt": "Describe both images in order."},
            images,
            (),
            64,
        )


def prepare_fixture(processor, item, images, audios):
    # The official scripts send the text item first. Preserve that order
    # through chat templating before passing the media to the processor.
    content = [{"type": "text", "text": item["prompt"]}]
    content.extend({"type": "image"} for _ in images)
    content.extend({"type": "audio"} for _ in audios)
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return processor(prompt, images=images, audios=audios, return_tensors="pt")


def native_generator(args, processor):
    from infinilm import _core as core
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import GenerationConfig, InferEngine
    from infinilm.modeling_utils import load_model_state_dict_by_file

    model = InferEngine(
        str(args.checkpoint),
        device=core.device(args.device),
        distributed_config=DistConfig(tp_device_ids=list(range(args.tp))),
        cache_config=StaticKVCacheConfig(1, args.capacity),
    )
    load_model_state_dict_by_file(model, str(args.checkpoint), dtype=model.dtype)

    def generate(batch, limit):
        ids, media = processor.native_inputs(batch)
        settings = GenerationConfig(max_new_tokens=limit, temperature=0, top_k=1)
        return [
            int(token.to_numpy()[0]) for token in model.generate(ids, settings, **media)
        ]

    return generate


def reference_generator(args, is_moe):
    from transformers import Gemma4ForConditionalGeneration

    if args.device == "metax":
        # MACA PyTorch cannot concatenate its rank-one lazy empty cache with a
        # rank-four KV cache. Preserve the empty length with the final rank.
        from transformers.cache_utils import DynamicLayer

        initialize = DynamicLayer.lazy_initialization

        def initialize_cache(layer, keys, values):
            initialize(layer, keys, values)
            if layer.keys.ndim != keys.ndim:
                layer.keys = keys[..., :0, :]
                layer.values = values[..., :0, :]

        DynamicLayer.lazy_initialization = initialize_cache

    expert_options = {"experts_implementation": "eager"} if is_moe else {}
    model = Gemma4ForConditionalGeneration.from_pretrained(
        args.checkpoint,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="balanced" if args.tp > 1 else {"": 0},
        max_memory={rank: "53GiB" for rank in range(args.tp)},
        local_files_only=True,
        **expert_options,
    ).eval()
    if any(parameter.device.type != "cuda" for parameter in model.parameters()):
        raise RuntimeError("Reference model was offloaded from the GPU")

    def generate(batch, limit):
        length = batch.input_ids.shape[-1]
        batch = batch.to("cuda:0")
        for name in ("pixel_values", "input_features"):
            if name in batch:
                batch[name] = batch[name].to(torch.bfloat16)
        with torch.inference_mode():
            output = model.generate(**batch, max_new_tokens=limit, do_sample=False)
        return output[0, length:].tolist()

    return generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["native", "reference"])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["metax", "cuda"], default="metax")
    parser.add_argument("--tp", type=int, choices=[1, 2], default=1)
    parser.add_argument("--capacity", type=int, default=4352)
    parser.add_argument(
        "--case", action="append", help="Run only the specified fixture IDs"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    processor = Gemma4MediaProcessor(args.checkpoint)
    config = json.loads((args.checkpoint / "config.json").read_text(encoding="utf-8"))
    cases = list(
        fixtures(args.package / "assets", config.get("audio_config") is not None)
    )
    if args.case:
        known = {item["id"] for item, _, _, _ in cases}
        if missing := set(args.case) - known:
            parser.error("Unknown fixture IDs: " + ", ".join(sorted(missing)))
        cases = [case for case in cases if case[0]["id"] in args.case]
    generate = (
        native_generator(args, processor)
        if args.backend == "native"
        else reference_generator(
            args, config["text_config"].get("enable_moe_block", False)
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as target:
        for item, images, audio, limit in cases:
            batch = prepare_fixture(processor, item, images, audio)
            input_ids = batch.input_ids[0].tolist()
            if len(input_ids) + limit > args.capacity:
                raise ValueError(f"{item['id']} exceeds the configured cache capacity")
            output_ids = generate(batch, limit)
            if not output_ids:
                raise RuntimeError(f"{item['id']} did not generate a token")
            row = {
                "id": item["id"],
                "input_sha256": hashlib.sha256(
                    json.dumps(input_ids).encode()
                ).hexdigest(),
                "input_tokens": len(input_ids),
                "output_ids": output_ids,
                "output": processor.tokenizer.decode(
                    output_ids, skip_special_tokens=True
                ),
            }
            print(json.dumps(row, ensure_ascii=False), file=target, flush=True)


if __name__ == "__main__":
    main()
