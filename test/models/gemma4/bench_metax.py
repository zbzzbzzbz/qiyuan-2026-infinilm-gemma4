"""Profile direct greedy Gemma inference on an otherwise idle MetaX host."""

import argparse
import hashlib
import json
import re
import statistics
import subprocess
import threading
import time
from pathlib import Path

import torch
from compare_official import fixtures, prepare_fixture
from infinilm import _core as core
from infinilm.cache import StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file
from infinilm.processors.gemma4_processor import Gemma4MediaProcessor


class TimedEngine(InferEngine):
    def forward(self, *args, **kwargs):
        start = time.perf_counter_ns()
        output = super().forward(*args, **kwargs)
        token = int(output.to_numpy().reshape(-1)[0])
        end = time.perf_counter_ns()
        self.steps.append((token, (end - start) / 1e6, end))
        return output


def memory(samples, stop):
    while not stop.is_set():
        text = subprocess.check_output(["mx-smi", "--show-memory"], text=True)
        used = re.findall(r"(?m)^\s*vram used\s*:\s*(\d+) KB", text)
        samples.append((time.perf_counter_ns(), [int(k) / 1024 for k in used]))
        stop.wait(0.2)


def exact_ids(processor):
    prompt = (
        "The trail follows a narrow river through a forest. The rangers check the water level and weather. "
        "At noon they compare their notes and choose a route back. "
    ) * 180
    ids = processor.prepare(prompt + "What is the setting of this passage?")[
        "input_ids"
    ].long()
    if ids.shape[1] < 2048:
        raise ValueError("Text template is too short")
    return torch.cat((ids[:, :2016], ids[:, -32:]), dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tp", type=int, choices=[1, 2], required=True)
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Short functional probes only, no performance results",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    processor = Gemma4MediaProcessor(args.model)
    config = json.loads((args.model / "config.json").read_text())
    audio = config.get("audio_config") is not None
    model = TimedEngine(
        str(args.model),
        device=core.device("metax"),
        distributed_config=DistConfig(tp_device_ids=list(range(args.tp))),
        cache_config=StaticKVCacheConfig(1, 4352),
    )
    load_model_state_dict_by_file(model, str(args.model), dtype=model.dtype)
    print(
        "libraries",
        sorted(
            {
                line.split()[-1]
                for line in Path("/proc/self/maps").read_text().splitlines()
                if any(s in line for s in ("infini", "mcdnn", "mcblas", "mccl"))
                and ".so" in line
            }
        ),
    )
    report = {
        "model": args.model.name,
        "ranks": args.tp,
        "trace": args.trace,
        "cases": {},
    }
    assets = args.package / "assets"
    manifest = json.loads((assets / "media_manifest.json").read_text())
    count = 2 if args.trace else 128
    samples = []
    stop = threading.Event()
    if not args.trace:
        threading.Thread(target=memory, args=(samples, stop), daemon=True).start()
    for name in ["text", "image", "audio"] if audio else ["text", "image"]:
        rows = []
        for i in range(1 if args.trace else 4):
            start = time.perf_counter_ns()
            if name == "text":
                host = (
                    processor.prepare("Hello")["input_ids"].long()
                    if args.trace
                    else exact_ids(processor)
                )
                media = {}
            else:
                asset = manifest[name + "s"][0]
                key = "images" if name == "image" else "audio"
                batch = processor.prepare(
                    asset["prompt"], **{key: [args.package / asset["path"]]}
                )
                host = batch["input_ids"].long()
                media = processor._native_media(batch)
            ids = core.from_torch(host)
            model.steps = []
            settings = GenerationConfig(
                max_new_tokens=count, temperature=0, top_k=1, stop_on_eos=False
            )
            begin = time.perf_counter_ns()
            result = model.generate(ids, settings, **media)
            end = time.perf_counter_ns()
            if len(result) != count or len(model.steps) != count:
                raise RuntimeError("Unexpected generation length")
            tokens = [s[0] for s in model.steps]
            print(name, i, host.shape, tokens[:3], flush=True)
            if args.trace:
                report["cases"][name] = tokens
                continue
            used = [v for t, v in samples if start <= t <= end]
            if not used or min(map(len, used)) < args.tp:
                raise RuntimeError("No device memory sample")
            rows.append(
                dict(
                    wall_ms=(end - begin) / 1e6,
                    ttft_ms=(model.steps[0][2] - start) / 1e6,
                    first_forward_ms=model.steps[0][1],
                    decode_ms=statistics.mean(s[1] for s in model.steps[1:]),
                    throughput=count * 1e9 / (end - begin),
                    **{
                        f"peak_mib_{r}": max(v[r] for v in used) for r in range(args.tp)
                    },
                )
            )
        if rows:
            report["cases"][name] = dict(
                input_sha256=hashlib.sha256(host.numpy().tobytes()).hexdigest(),
                input_tokens=host.shape[1],
                output_tokens=count,
                warmup=rows[0],
                measured=rows[1:],
                median={
                    k: statistics.median(row[k] for row in rows[1:]) for k in rows[0]
                },
            )
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    stop.set()
    if not args.trace:
        for item, images, audios, limit in fixtures(assets, audio):
            if item["id"] == "two-images":
                batch = prepare_fixture(processor, item, images, audios)
                ids, media = processor.native_inputs(batch)
                model.steps = []
                output = model.generate(
                    ids,
                    GenerationConfig(max_new_tokens=limit, temperature=0, top_k=1),
                    **media,
                )
                if not output:
                    raise RuntimeError("Empty two-image response")
                report["two_images"] = processor.tokenizer.decode(
                    [int(t.to_numpy()[0]) for t in output], skip_special_tokens=True
                )
                args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
