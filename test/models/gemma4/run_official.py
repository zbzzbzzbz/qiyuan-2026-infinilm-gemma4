"""Exercise the standard InfiniLM server with the unmodified contest harness."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--api-url", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    assets = args.package / "assets"
    manifest = assets / "media_manifest.json"
    model_config = json.loads(
        (args.checkpoint / "config.json").read_text(encoding="utf-8")
    )
    modalities = ["text", "image"]
    if model_config.get("audio_config") is not None:
        modalities.append("audio")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    common = ["--api-url", args.api_url, "--model", args.checkpoint.name]

    def run(name, *options, check=True):
        return subprocess.run(
            [sys.executable, str(args.package / "scripts" / name), *map(str, options)],
            check=check,
        )

    run("verify_assets.py", "--manifest", manifest)
    failed = []
    for modality in modalities:
        script = (
            "run_text_correctness.py"
            if modality == "text"
            else f"run_{modality}_inference.py"
        )
        selector = (
            ("--prompts", assets / "text_prompts.json")
            if modality == "text"
            else ("--manifest", manifest)
        )
        report_path = args.output_dir / f"{modality}.json"
        result = run(
            script,
            *common,
            *selector,
            "--output",
            report_path,
            check=False,
        )
        if result.returncode:
            failed.append(modality)
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not report["results"] or any(
            not row["output"].strip() for row in report["results"]
        ):
            failed.append(modality)
    if failed:
        raise SystemExit("Correctness check failed: " + ", ".join(failed))

    if args.benchmark:
        for modality in modalities:
            run(
                "run_benchmark.py",
                *common,
                "--tokenizer",
                args.checkpoint,
                "--manifest",
                manifest,
                "--config",
                assets / "benchmark_config.json",
                "--output-dir",
                args.output_dir,
                "--modality",
                modality,
            )
            report = args.output_dir / f"benchmark_{modality}.json"
            report = json.loads(report.read_text(encoding="utf-8"))
            if any(run["completion_tokens"] != 128 for run in report["runs"]):
                raise ValueError(
                    f"{modality} benchmark produced a non-128-token response"
                )


if __name__ == "__main__":
    main()
