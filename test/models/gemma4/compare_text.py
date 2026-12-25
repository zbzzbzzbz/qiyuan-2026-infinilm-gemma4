"""Run real InfiniLM greedy generation against a precomputed Transformers JSONL."""

import argparse
import json
from pathlib import Path

from infinilm import _core as core
from infinilm.cache import StaticKVCacheConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.reference.read_text().splitlines()][
        : args.limit
    ]
    metadata = json.loads(args.reference.with_name("metadata.json").read_text())
    limit = metadata["generation_config"]["max_new_tokens"]
    capacity = max(len(row["input_ids"]) for row in rows) + limit
    model = InferEngine(
        str(args.model),
        device=core.device("cuda"),
        cache_config=StaticKVCacheConfig(1, capacity),
    )
    load_model_state_dict_by_file(model, str(args.model), dtype=model.dtype)
    generation = GenerationConfig(max_new_tokens=limit, temperature=0, top_k=1)
    mismatches = 0
    with args.output.open("w") as stream:
        for row in rows:
            tokens = core.from_list([row["input_ids"]], dtype=core.int64)
            actual = [int(t.to_numpy()[0]) for t in model.generate(tokens, generation)]
            match = actual == row["generated_token_ids"]
            mismatches += int(not match)
            result = dict(id=row["id"], generated_token_ids=actual, exact=match)
            print(json.dumps(result), file=stream, flush=True)
            print(row["id"], "match" if match else "mismatch", actual[:12], flush=True)
    print(f"Exact greedy matches: {len(rows) - mismatches}/{len(rows)}")
    return bool(mismatches)


if __name__ == "__main__":
    raise SystemExit(main())
