"""Compare image and audio prompts using isolated reference and native GPU runs."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image


def cases(directory, images_only=False):
    red, blue = directory / "red.png", directory / "blue.png"
    Image.new("RGB", (192, 192), "red").save(red)
    Image.new("RGB", (312, 144), "blue").save(blue)
    sound = Path("/usr/share/sounds/alsa")
    for path in (red, blue):
        yield path.stem, "What color is the image? Answer with one word.", [path], []
    yield (
        "two_images",
        "Name the colors of the first and second images in order.",
        [blue, red],
        [],
    )
    if not images_only:
        for name in ("Front_Left", "Front_Right"):
            yield name, "Transcribe the spoken words.", [], [sound / (name + ".wav")]


def prepare_ascend_reference(processor, prompt, images, audio):
    content = [{"type": "image"} for _ in images]
    content.extend({"type": "audio"} for _ in audio)
    content.append({"type": "text", "text": prompt})
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    pixels = []
    for path in images:
        with Image.open(path) as image:
            pixels.append(image.convert("RGB"))
    media = {"images": pixels} if pixels else {}
    if audio:
        from infinilm.processors.gemma4_processor import load_audio

        rate = processor.feature_extractor.sampling_rate
        media.update(
            audio=[load_audio(path, rate) for path in audio], sampling_rate=rate
        )
    return processor(text=text, return_tensors="pt", **media)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=["reference", "native"])
    parser.add_argument("model", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", choices=["cuda", "ascend"], default="cuda")
    parser.add_argument(
        "--audio",
        action="append",
        type=Path,
        default=[],
        help="Compare only the supplied audio clips",
    )
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    ascend = args.device == "ascend"
    torch_device = "npu:0" if ascend else "cuda"
    if ascend and args.backend == "reference":
        import torch_npu  # noqa: F401
        from transformers import AutoProcessor

        torch.npu.set_device(0)
        processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)

        def prepare(prompt, images, audio):
            return prepare_ascend_reference(processor, prompt, images, audio)

        decoder = processor
    else:
        from infinilm.processors.gemma4_processor import Gemma4MediaProcessor

        processor = Gemma4MediaProcessor(args.model)
        prepare = processor.prepare
        decoder = processor.processor
    name = args.model.name
    if args.backend == "reference":
        from transformers import Gemma4ForConditionalGeneration

        model = (
            Gemma4ForConditionalGeneration.from_pretrained(
                args.model,
                dtype=torch.bfloat16,
                attn_implementation="eager",
                local_files_only=True,
            )
            .to(torch_device)
            .eval()
        )
    else:
        from infinilm import _core as core
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.infer_engine import GenerationConfig, InferEngine
        from infinilm.modeling_utils import load_model_state_dict_by_file

        model = InferEngine(
            str(args.model),
            device=core.device(args.device),
            cache_config=StaticKVCacheConfig(1, 2048),
        )
        load_model_state_dict_by_file(model, str(args.model), dtype=model.dtype)
    rows = []
    inputs = (
        [
            (f"audio_{path.stem}", "Transcribe the spoken words.", [], [path])
            for path in args.audio
        ]
        if args.audio
        else cases(args.directory, images_only=ascend)
    )
    for label, prompt, images, audio in inputs:
        batch = prepare(prompt, images, audio)
        if args.backend == "reference":
            batch = batch.to(torch_device, torch.bfloat16)
            result = model.generate(**batch, do_sample=False, max_new_tokens=64)
            tokens = result[0, batch.input_ids.shape[1] :].tolist()
        else:
            ids, kwargs = processor.native_inputs(batch)
            tokens = [
                int(t.to_numpy()[0])
                for t in model.generate(
                    ids, GenerationConfig(max_new_tokens=64, top_k=1), **kwargs
                )
            ]
        row = dict(
            case=label,
            tokens=tokens,
            text=decoder.decode(tokens, skip_special_tokens=True),
        )
        print(row, flush=True)
        rows.append(row)
    (args.directory / f"{name}-{args.backend}.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2)
    )
    if args.backend == "native":
        expected = json.loads((args.directory / f"{name}-reference.json").read_text())
        if rows != expected:
            raise AssertionError(
                "Token mismatch: "
                + str([r["case"] for r, e in zip(rows, expected) if r != e])
            )


if __name__ == "__main__":
    main()
