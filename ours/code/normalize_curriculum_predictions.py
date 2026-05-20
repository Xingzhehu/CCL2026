import argparse
import json
from collections import Counter
from pathlib import Path

from evaluate_curriculum_predictions import normalize_prediction


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def normalize_records(input_records, predictions):
    if len(input_records) != len(predictions):
        raise ValueError(f"Input/prediction length mismatch: {len(input_records)} vs {len(predictions)}")

    normalized = []
    entity_stats = Counter()
    relation_stats = Counter()
    for input_record, prediction in zip(input_records, predictions):
        item, ent_stats, rel_stats = normalize_prediction(prediction, input_record)
        normalized.append(item)
        entity_stats.update(ent_stats)
        relation_stats.update(rel_stats)

    stats = {
        "records": len(normalized),
        "normalization": {
            "entity": dict(entity_stats),
            "relation": dict(relation_stats),
        },
    }
    return normalized, stats


def main():
    parser = argparse.ArgumentParser(description="Normalize model predictions into the CCL2026-MGBIE submission schema.")
    parser.add_argument("--input_file", required=True, help="Original input JSON, e.g. dataset/test_A.json.")
    parser.add_argument("--pred_file", required=True, help="Raw parsed predictions from infer_curriculum_lora.py.")
    parser.add_argument("--output_file", required=True, help="Submission-ready normalized JSON.")
    parser.add_argument("--stats_file", help="Optional normalization statistics JSON.")
    args = parser.parse_args()

    input_records = load_json(args.input_file)
    predictions = load_json(args.pred_file)
    normalized, stats = normalize_records(input_records, predictions)

    dump_json(args.output_file, normalized)
    if args.stats_file:
        dump_json(args.stats_file, stats)
    print(json.dumps({"records": stats["records"], "output_file": args.output_file}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
