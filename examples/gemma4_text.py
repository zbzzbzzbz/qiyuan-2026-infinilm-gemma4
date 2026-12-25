"""Generate a text reply with InfiniLM on one accelerator."""

import argparse

from infinilm import _core as core
from infinilm.cache import StaticKVCacheConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file
from infinilm.processors.gemma4_processor import Gemma4MediaProcessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Local Gemma 4 E2B-it or E4B-it directory")
    parser.add_argument("prompt")
    parser.add_argument(
        "--image",
        action="append",
        default=[],
        help="Image path; repeat for multiple images",
    )
    parser.add_argument(
        "--audio", action="append", default=[], help="PCM16 WAV or MP3 path"
    )
    parser.add_argument("--device", choices=("cuda", "metax", "ascend"), default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--show-token-ids", action="store_true")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.device == "ascend" and core.get_device_count("ascend") < 1:
        parser.error("No Ascend device is visible to InfiniRT")

    processor = Gemma4MediaProcessor(args.model)
    batch = processor.prepare(args.prompt, args.image, args.audio)
    ids, media = processor.native_inputs(batch)
    model = InferEngine(
        args.model,
        device=core.device(args.device),
        cache_config=StaticKVCacheConfig(1, ids.shape[1] + args.max_new_tokens),
    )
    load_model_state_dict_by_file(model, args.model, dtype=model.dtype)
    generation = GenerationConfig(
        max_new_tokens=args.max_new_tokens, temperature=0, top_k=1
    )
    output = [
        int(token.to_numpy()[0]) for token in model.generate(ids, generation, **media)
    ]
    print(processor.processor.decode(output, skip_special_tokens=True))
    if args.show_token_ids:
        print(f"device={args.device}:0 output_token_ids={output}")


if __name__ == "__main__":
    main()
