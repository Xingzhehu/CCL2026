import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


ENTITY_LABELS = {"ABS", "BIS", "BM", "CHR", "CROP", "CROSS", "GENE", "GST", "MRK", "QTL", "TRT", "VAR"}
RELATION_LABELS = {"AFF", "CON", "HAS", "LOI", "OCI", "USE"}


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def find_all_spans(text, needle):
    if not needle:
        return []
    spans = []
    start = 0
    while True:
        index = text.find(needle, start)
        if index < 0:
            return spans
        spans.append((index, index + len(needle)))
        start = index + 1


def parse_int(value):
    try:
        return int(value)
    except Exception:
        return None


def valid_span(text, start, end, mention=None):
    if not isinstance(start, int) or not isinstance(end, int):
        return False
    if not (0 <= start < end <= len(text)):
        return False
    return mention is None or text[start:end] == mention


def valid_offsets(text, start, end):
    return isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text)


def choose_span(candidates, preferred=None):
    if not candidates:
        return None
    if preferred is None:
        return candidates[0]
    return min(candidates, key=lambda item: (abs(item[0] - preferred), item[0], item[1]))


def entity_key(entity):
    return entity["start"], entity["end"], entity["label"]


def relation_key(relation):
    return (
        relation["head_start"],
        relation["head_end"],
        relation["head_type"],
        relation["tail_start"],
        relation["tail_end"],
        relation["tail_type"],
        relation["label"],
    )


def normalize_entities(prediction, text):
    raw_entities = prediction.get("entities", []) if isinstance(prediction, dict) else []
    normalized = []
    seen = set()
    stats = Counter()

    for raw in raw_entities:
        if not isinstance(raw, dict):
            stats["invalid_entity_object"] += 1
            continue
        label = str(raw.get("label", "")).strip()
        mention = str(raw.get("text", ""))
        if label not in ENTITY_LABELS:
            stats["invalid_entity_label"] += 1
            continue
        start = parse_int(raw.get("start"))
        end = parse_int(raw.get("end"))

        if valid_offsets(text, start, end):
            span = (start, end)
            stats["span_from_prediction"] += 1
        else:
            span = choose_span(find_all_spans(text, mention), start)
            if span is None:
                stats["entity_span_not_found"] += 1
                continue
            stats["span_from_text_search"] += 1

        item = {"start": span[0], "end": span[1], "text": text[span[0] : span[1]], "label": label}
        key = entity_key(item)
        if key in seen:
            stats["duplicate_entity"] += 1
            continue
        seen.add(key)
        normalized.append(item)

    normalized.sort(key=lambda item: (item["start"], item["end"], item["label"]))
    return normalized, stats


def build_entity_indexes(entities):
    by_text = defaultdict(list)
    by_full = {}
    for entity in entities:
        by_text[(entity["text"], entity["label"])].append(entity)
        by_text[(entity["text"], None)].append(entity)
        by_full[(entity["start"], entity["end"], entity["label"])] = entity
    return by_text, by_full


def resolve_relation_endpoint(raw, prefix, text, entities, by_text, by_full):
    mention = str(raw.get(prefix, ""))
    label = str(raw.get(f"{prefix}_type", "")).strip()
    start = parse_int(raw.get(f"{prefix}_start"))
    end = parse_int(raw.get(f"{prefix}_end"))

    if label in ENTITY_LABELS and valid_span(text, start, end, mention):
        exact = by_full.get((start, end, label))
        if exact is not None:
            return exact, "full"

    candidates = []
    if label in ENTITY_LABELS:
        candidates = by_text.get((mention, label), [])
    if not candidates:
        candidates = by_text.get((mention, None), [])
    if not candidates:
        return None, "missing"
    if start is None:
        return candidates[0], "text"
    return min(candidates, key=lambda item: (abs(item["start"] - start), item["start"], item["end"])), "text"


def normalize_relations(prediction, text, entities):
    raw_relations = prediction.get("relations", []) if isinstance(prediction, dict) else []
    by_text, by_full = build_entity_indexes(entities)
    normalized = []
    seen = set()
    stats = Counter()

    for raw in raw_relations:
        if not isinstance(raw, dict):
            stats["invalid_relation_object"] += 1
            continue
        label = str(raw.get("label", "")).strip()
        if label not in RELATION_LABELS:
            stats["invalid_relation_label"] += 1
            continue

        head, head_source = resolve_relation_endpoint(raw, "head", text, entities, by_text, by_full)
        tail, tail_source = resolve_relation_endpoint(raw, "tail", text, entities, by_text, by_full)
        if head is None or tail is None:
            stats["endpoint_not_in_entities"] += 1
            continue
        if entity_key(head) == entity_key(tail):
            stats["self_relation"] += 1
            continue

        item = {
            "head": head["text"],
            "head_start": head["start"],
            "head_end": head["end"],
            "head_type": head["label"],
            "tail": tail["text"],
            "tail_start": tail["start"],
            "tail_end": tail["end"],
            "tail_type": tail["label"],
            "label": label,
        }
        key = relation_key(item)
        if key in seen:
            stats["duplicate_relation"] += 1
            continue
        seen.add(key)
        normalized.append(item)
        stats[f"resolved_{head_source}_{tail_source}"] += 1

    normalized.sort(key=lambda item: (item["head_start"], item["head_end"], item["tail_start"], item["tail_end"], item["label"]))
    return normalized, stats


def normalize_prediction(prediction, gold_record):
    text = gold_record["text"]
    entities, entity_stats = normalize_entities(prediction or {}, text)
    relations, relation_stats = normalize_relations(prediction or {}, text, entities)
    return {"text": text, "entities": entities, "relations": relations}, entity_stats, relation_stats


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    score = 0.5 * f1 + 0.25 * precision + 0.25 * recall
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1, "score": score}


def compute_global(gold_sets, pred_sets):
    gold = set().union(*gold_sets) if gold_sets else set()
    pred = set().union(*pred_sets) if pred_sets else set()
    return prf(len(gold & pred), len(pred - gold), len(gold - pred))


def compute_by_label(gold_items, pred_items, label_index):
    labels = sorted({item[label_index] for item in gold_items} | {item[label_index] for item in pred_items})
    result = {}
    for label in labels:
        gold = {item for item in gold_items if item[label_index] == label}
        pred = {item for item in pred_items if item[label_index] == label}
        result[label] = prf(len(gold & pred), len(pred - gold), len(gold - pred))
    return result


def evaluate(gold_records, predictions):
    if len(gold_records) != len(predictions):
        raise ValueError(f"Gold/prediction length mismatch: {len(gold_records)} vs {len(predictions)}")

    normalized_predictions = []
    entity_stats = Counter()
    relation_stats = Counter()
    gold_entity_items = set()
    pred_entity_items = set()
    gold_relation_items = set()
    pred_relation_items = set()

    for idx, (gold, prediction) in enumerate(zip(gold_records, predictions)):
        normalized, ent_stats, rel_stats = normalize_prediction(prediction, gold)
        normalized_predictions.append(normalized)
        entity_stats.update(ent_stats)
        relation_stats.update(rel_stats)

        for entity in gold.get("entities", []):
            gold_entity_items.add((idx, *entity_key(entity)))
        for entity in normalized["entities"]:
            pred_entity_items.add((idx, *entity_key(entity)))
        for relation in gold.get("relations", []):
            gold_relation_items.add((idx, *relation_key(relation)))
        for relation in normalized["relations"]:
            pred_relation_items.add((idx, *relation_key(relation)))

    entity_metrics = prf(
        len(gold_entity_items & pred_entity_items),
        len(pred_entity_items - gold_entity_items),
        len(gold_entity_items - pred_entity_items),
    )
    relation_metrics = prf(
        len(gold_relation_items & pred_relation_items),
        len(pred_relation_items - gold_relation_items),
        len(gold_relation_items - pred_relation_items),
    )

    total_score = 0.4 * entity_metrics["score"] + 0.6 * relation_metrics["score"]
    entity_by_label = compute_by_label(gold_entity_items, pred_entity_items, 3)
    relation_by_label = compute_by_label(gold_relation_items, pred_relation_items, 7)

    metrics = {
        "records": len(gold_records),
        "entity": entity_metrics,
        "relation": relation_metrics,
        "total_score": total_score,
        "entity_by_label": entity_by_label,
        "relation_by_label": relation_by_label,
        "normalization": {
            "entity": dict(entity_stats),
            "relation": dict(relation_stats),
        },
    }
    return metrics, normalized_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold_file", default="ours/dataset/dev_local.json")
    parser.add_argument("--pred_file", required=True)
    parser.add_argument("--metrics_file")
    parser.add_argument("--normalized_output_file")
    args = parser.parse_args()

    gold_records = load_json(args.gold_file)
    predictions = load_json(args.pred_file)
    metrics, normalized = evaluate(gold_records, predictions)

    if args.metrics_file:
        dump_json(args.metrics_file, metrics)
    if args.normalized_output_file:
        dump_json(args.normalized_output_file, normalized)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
