"""Gemma 4 chat formatting, image patching and waveform preprocessing."""

import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image
from transformers import AutoProcessor

from ..llm.static_scheduler import StaticSchedulerOutput
from .basic_llm_processor import BasicLLMProcessor


def load_wave(path, rate):
    """Read PCM16 WAV, mix to mono, and resample to the processor's sample rate."""
    with wave.open(str(path), "rb") as src:
        if src.getsampwidth() != 2:
            raise ValueError("Expected 16-bit PCM WAV")
        samples = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2")
        samples = samples.reshape(-1, src.getnchannels()).mean(axis=1) / 32768.0
        source_rate = src.getframerate()
    if not len(samples):
        raise ValueError("Empty audio clip")
    if source_rate != rate:
        count = round(len(samples) * rate / source_rate)
        samples = np.interp(
            np.arange(count) * source_rate / rate, np.arange(len(samples)), samples
        )
    return samples.astype(np.float32)


class Gemma4MediaProcessor(BasicLLMProcessor):
    supports_audio_inputs = True

    def __init__(self, model_path):
        self.processor = AutoProcessor.from_pretrained(
            model_path, local_files_only=True
        )
        self.tokenizer = self.processor.tokenizer

    def prepare(self, prompt, images=(), audio=()):
        content = [{"type": "image"} for _ in images] + [
            {"type": "audio"} for _ in audio
        ]
        content.append({"type": "text", "text": prompt})
        text = self.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return self(text, images=images, audios=audio, return_tensors="pt")

    def apply_chat_template(self, conversation, **kwargs):
        messages = []
        for message in conversation:
            content = message["content"]
            if isinstance(content, list):
                content = [
                    {"type": item["type"].removesuffix("_url")}
                    if item["type"] in {"image_url", "audio_url"}
                    else item
                    for item in content
                ]
            messages.append({**message, "content": content})
        kwargs.setdefault("enable_thinking", False)
        return self.processor.apply_chat_template(messages, **kwargs)

    def __call__(
        self,
        prompt,
        images=None,
        videos=None,
        audios=None,
        return_tensors=None,
        **kwargs,
    ):
        if videos:
            raise ValueError("Gemma 4 video inputs are unsupported")
        media = {}
        if images:
            pixels = []
            for image in images:
                if isinstance(image, Image.Image):
                    pixels.append(image.convert("RGB"))
                else:
                    with Image.open(image) as im:
                        pixels.append(im.convert("RGB"))
            media["images"] = pixels
        if audios:
            extractor = getattr(self.processor, "feature_extractor", None)
            if extractor is None:
                raise ValueError("This Gemma 4 checkpoint does not support audio")
            rate = extractor.sampling_rate
            media["audio"] = [load_audio(path, rate) for path in audios]
            media["sampling_rate"] = rate
        return self.processor(
            text=prompt, return_tensors=return_tensors, **media, **kwargs
        )

    def build_model_inputs(
        self, scheduler_output, temperature=1.0, top_p=0.8, top_k=1, **kwargs
    ):
        if not isinstance(scheduler_output, StaticSchedulerOutput):
            raise ValueError("Gemma 4 requires the static KV cache")
        if scheduler_output.num_requests != 1:
            raise ValueError("Gemma 4 currently supports one request at a time")
        inputs = super().build_model_inputs(
            scheduler_output, temperature, top_p, top_k, **kwargs
        )
        if scheduler_output.is_prefill:
            processed = scheduler_output.scheduled_requests[0].processed_inputs
            if processed is not None:
                media = self._native_media(processed)
                if media["pixel_values"]:
                    inputs.update(media)
        return inputs

    def native_inputs(self, batch):
        from infinilm import _core as core

        return core.from_torch(batch["input_ids"].long()), self._native_media(batch)

    @staticmethod
    def _native_media(batch):
        import torch

        from infinilm import _core as core

        values, metadata = [], []
        for data, coords in (
            ("pixel_values", "image_position_ids"),
            ("input_features", "input_features_mask"),
        ):
            if data in batch:
                values.append(core.from_torch(batch[data].to(torch.bfloat16)))
                metadata.append(core.from_torch(batch[coords].long()))
        return {"pixel_values": values, "tgt_sizes": metadata}


def load_audio(path, rate):
    path = Path(path)
    if not path.is_file():
        raise ValueError("Gemma 4 audio must be a local file")
    if path.suffix.lower() == ".wav":
        return load_wave(path, rate)
    if path.suffix.lower() != ".mp3":
        raise ValueError("Gemma 4 audio must be PCM16 WAV or MP3")
    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path.resolve()),
                "-f",
                "f32le",
                "-ac",
                "1",
                "-ar",
                str(rate),
                "pipe:1",
            ],
            capture_output=True,
            check=True,
            timeout=30,
        )
    except FileNotFoundError as exc:
        raise ValueError("Install ffmpeg to decode MP3 input") from exc
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ValueError("Could not decode the Gemma 4 MP3 input") from exc
    samples = np.frombuffer(result.stdout, dtype="<f4")
    if not samples.size:
        raise ValueError("Empty audio clip")
    return samples.copy()
