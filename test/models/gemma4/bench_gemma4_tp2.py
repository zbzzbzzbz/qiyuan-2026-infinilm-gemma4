"""Run a fixed-length, batch-1 Gemma 4 latency benchmark."""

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
from infinilm import _core as core
from infinilm.cache import StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file
from infinilm.processors.gemma4_processor import Gemma4MediaProcessor

INPUT_TOKENS = 2048
OUTPUT_TOKENS = 128
WARMUPS = 1
RUNS = 3
PARAGRAPH = (
    "The trail follows a narrow river through a forest. In the morning, the "
    "rangers check the weather, record the water level, and look for tracks. "
    "They carry a radio and a map because some bends in the valley have no "
    "signal. At noon they compare their notes and choose a safe route back. "
)


class TimedEngine(InferEngine):
    """Mark the first token ready while using the normal generation loop."""

    first_token_at = None

    def __call__(self, *args, **kwargs):
        output = super().__call__(*args, **kwargs)
        if self.first_token_at is None:
            torch.cuda.synchronize(0)
            torch.cuda.synchronize(1)
            self.first_token_at = time.perf_counter()
        return output


class MemorySampler:
    """Sample whole-device memory independently of the inference loop."""

    def __init__(self, gpu_uuid, device):
        self.device = device
        self.process = subprocess.Popen(
            ["stdbuf", "-oL", "mx-smi", "-i", gpu_uuid, "-l", "50"]
            if device == "metax"
            else [
                "nvidia-smi",
                "-i",
                gpu_uuid,
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "--loop-ms=50",
            ],
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.samples = []
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self.read_samples, daemon=True)
        self.thread.start()

    def read_samples(self):
        for line in self.process.stdout:
            value = line.strip()
            if self.device == "metax":
                match = re.search(r"(\d+)\s*/\s*\d+ MiB", value)
                value = match.group(1) if match else ""
            if value.isdecimal():
                self.samples.append((time.perf_counter(), int(value)))
                self.ready.set()

    def peak(self, start, end):
        values = [value for stamp, value in list(self.samples) if start <= stamp <= end]
        if not values:
            raise RuntimeError("No GPU memory samples during the request")
        return max(values)

    def close(self):
        self.process.terminate()
        self.process.wait()
        self.thread.join()
        self.process.stdout.close()


def text_prompt(processor):
    tokenizer = processor.processor.tokenizer
    body = tokenizer.encode(PARAGRAPH * 100, add_special_tokens=False)
    for length in range(INPUT_TOKENS, INPUT_TOKENS - 128, -1):
        prompt = tokenizer.decode(body[:length], clean_up_tokenization_spaces=False)
        if processor.prepare(prompt).input_ids.shape[1] == INPUT_TOKENS:
            return prompt
    raise RuntimeError("Could not prepare a prompt of exactly 2048 tokens")


def make_cases(processor, fixture_dir):
    photo_a = fixture_dir / "photo_a.png"
    photo_b = fixture_dir / "photo_b.png"
    short = fixture_dir / "speech_5s.wav"
    long = fixture_dir / "speech_20s.wav"
    picture_prompt = "Describe the main objects in the pictures."
    audio_prompt = "Transcribe the spoken words."
    return [
        ("text_2048", text_prompt(processor), (), ()),
        ("image_one", picture_prompt, (photo_a,), ()),
        ("image_two", picture_prompt, (photo_a, photo_b), ()),
        ("audio_5s", audio_prompt, (), (short,)),
        ("audio_20s", audio_prompt, (), (long,)),
    ]


def run_request(engine, processor, case, generation, memory, answers=None):
    _, prompt, images, audio = case
    engine.first_token_at = None
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    started = time.perf_counter()
    batch = processor.prepare(prompt, images, audio)
    ids, media = processor.native_inputs(batch)
    prepared = time.perf_counter()
    output_ids = engine.generate(ids, generation, **media)
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    finished = time.perf_counter()

    if len(output_ids) != OUTPUT_TOKENS or engine.first_token_at is None:
        raise RuntimeError(f"Expected 128 generated tokens, received {len(output_ids)}")
    if answers is not None:
        answers.append([int(t.to_numpy()[0]) for t in output_ids])
    first_token = engine.first_token_at
    return {
        "preprocess_ms": (prepared - started) * 1000,
        "first_engine_step_ms": (first_token - prepared) * 1000,
        "ttft_ms": (first_token - started) * 1000,
        "tpot_ms": (finished - first_token) * 1000 / (OUTPUT_TOKENS - 1),
        "total_ms": (finished - started) * 1000,
        "generated_tokens_per_s": OUTPUT_TOKENS / (finished - started),
        **{f"gpu{i}_peak_mib": m.peak(started, finished) for i, m in enumerate(memory)},
    }


def describe_case(processor, case):
    label, prompt, images, audio = case
    batch = processor.prepare(prompt, images, audio)
    token_ids = batch.input_ids[0].tolist()
    shapes = {
        key: list(batch[key].shape)
        for key in ("pixel_values", "input_features")
        if key in batch
    }
    if "input_features_mask" in batch:
        shapes["valid_audio_frames"] = int(batch.input_features_mask.sum())
    return {
        "name": label,
        "prompt": prompt,
        "input_tokens": len(token_ids),
        "input_ids_sha256": hashlib.sha256(json.dumps(token_ids).encode()).hexdigest(),
        "media": [
            {"name": file.name, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
            for file in (*images, *audio)
        ],
        "processor_shapes": shapes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-generations", action="store_true")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "metax"), default="cuda")
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Select exactly two GPUs with CUDA_VISIBLE_DEVICES")

    processor = Gemma4MediaProcessor(args.model)
    cases = make_cases(processor, args.fixtures)
    if not json.loads((args.model / "config.json").read_text()).get("audio_config"):
        cases = [case for case in cases if not case[3]]
    descriptions = [describe_case(processor, case) for case in cases]
    cache_length = max(item["input_tokens"] for item in descriptions) + OUTPUT_TOKENS
    engine = TimedEngine(
        str(args.model),
        device=core.device(args.device),
        distributed_config=DistConfig(tp_device_ids=[0, 1]),
        cache_config=StaticKVCacheConfig(1, cache_length),
    )
    load_model_state_dict_by_file(engine, str(args.model), dtype=engine.dtype)
    smoke_ids, smoke_media = processor.native_inputs(
        processor.prepare("What is 2 + 2? Reply with just the number.")
    )
    one = engine.generate(
        smoke_ids,
        GenerationConfig(max_new_tokens=1, temperature=0, top_k=1, stop_on_eos=False),
        **smoke_media,
    )
    print("TP2 smoke first token:", int(one[0].to_numpy()[0]), flush=True)
    generation = GenerationConfig(
        max_new_tokens=OUTPUT_TOKENS, stop_on_eos=False, temperature=0, top_k=1
    )
    result = {
        "model": args.model.name,
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "gpu": torch.cuda.get_device_name(0),
        "tp_size": 2,
        "gpu_ids": [0, 1],
        "gpu_memory_sample_period_ms": 50,
        "batch_size": 1,
        "static_kv_cache_length": cache_length,
        "output_tokens": OUTPUT_TOKENS,
        "stop_on_eos": False,
        "warmup_runs": WARMUPS,
        "measured_runs": RUNS,
        "timing_scope": "Per-request processor and generation; excludes model loading and output text decoding.",
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    memory = [MemorySampler(str(i), args.device) for i in (0, 1)]
    try:
        if not all(m.ready.wait(5) for m in memory):
            raise RuntimeError("GPU monitor did not provide memory samples")
        for case, description in zip(cases, descriptions, strict=True):
            print(
                f"{description['name']}: {description['input_tokens']} input tokens",
                flush=True,
            )
            answers = [] if args.record_generations else None
            warmup = [
                run_request(engine, processor, case, generation, memory, answers)
                for _ in range(WARMUPS)
            ]
            runs = [
                run_request(engine, processor, case, generation, memory, answers)
                for _ in range(RUNS)
            ]
            medians = {
                key: statistics.median(run[key] for run in runs) for key in runs[0]
            }
            result["cases"].append(
                dict(description, warmup=warmup, runs=runs, median=medians)
            )
            if answers is not None:
                if not all(row == answers[0] for row in answers):
                    raise RuntimeError("Greedy output changed between repetitions")
                result["cases"][-1].update(
                    output_ids=answers[0],
                    answer=processor.processor.decode(
                        answers[0], skip_special_tokens=True
                    ),
                )
            args.output.write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
            print(
                json.dumps({key: round(value, 2) for key, value in medians.items()}),
                flush=True,
            )
    finally:
        for m in memory:
            m.close()


if __name__ == "__main__":
    main()
