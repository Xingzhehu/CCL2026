import argparse
import json
import random
from collections import Counter
from pathlib import Path


ENTITY_LABELS = ["ABS", "BIS", "BM", "CHR", "CROP", "CROSS", "GENE", "GST", "MRK", "QTL", "TRT", "VAR"]
RELATION_LABELS = ["AFF", "CON", "HAS", "LOI", "OCI", "USE"]
LOW_FREQ_ENTITY_LABELS = {"CROSS", "GST", "BIS", "MRK"}
LOW_FREQ_RELATION_LABELS = {"USE", "OCI"}


NER_SYSTEM_PROMPT = (
    "You are an information extraction model for agricultural breeding literature. "
    "Identify entity mentions in the input text. Return JSON only. "
    "Use only exact substrings that appear in the text. Do not infer absent entities. "
    "Entity boundaries should be minimal but complete."
)

RE_SYSTEM_PROMPT = (
    "You are an information extraction model for agricultural breeding literature. "
    "Given a text and a list of entity mentions, identify semantic relations between those entities. "
    "Return JSON only. Do not create new entities. Do not infer relations from co-occurrence alone. "
    "A relation must have direct textual evidence."
)

JOINT_SYSTEM_PROMPT = (
    "You are an information extraction model for agricultural breeding literature. "
    "Identify entity mentions and semantic relations from the input text. Return JSON only. "
    "Relations must use entity texts that are present in the entities list. "
    "Use only exact substrings from the input text."
)

GENERAL_GUIDE = """General extraction rules:
1. Extract only mentions that literally appear in the input text. Do not translate, normalize, rewrite, or add external knowledge.
2. Entity boundaries should be minimal but complete. Include necessary modifiers when they define the biological meaning.
3. Do not infer a relation from co-occurrence, shared topic, or experimental background alone. A relation needs direct textual evidence.
4. If no entity or relation exists, return an empty array.
5. Return JSON only. Do not output markdown, comments, or explanations."""

ENTITY_GUIDE = """Allowed entity labels and examples:
1. CROP: crop names, species names, common crop categories, or Latin binomials that identify the research organism.
   Examples: sorghum, foxtail millet, Tartary buckwheat.
2. VAR: specific cultivar, variety, accession, genotype, inbred line, breeding line, mutant, transgenic line, population material, or named biological material.
   Examples: Jingu 21, An04-4783, LN-sensitive genotype.
3. TRT: phenotype, agronomic trait, quality trait, resistance/tolerance trait, physiological or biochemical trait, yield component, enzyme activity, metabolite content, or performance indicator.
   Examples: plant height, seed yield, drought resistance.
4. GST: growth stage, developmental stage, investigation stage, treatment stage, or measurement time point in crop development.
   Examples: seedling stage, booting stage, maturity stage.
5. GENE: concrete gene name, candidate gene, gene family member, gene symbol, transcription factor name, or functional gene.
   Examples: Waxy, ABI5, FtIST1.
6. QTL: QTL, MQTL, quantitative trait locus, resistance locus, genetic locus, mapped interval, or locus object linked to a quantitative trait.
   Examples: qPH3.1, QGOA-2H-2, QTL regions.
7. MRK: molecular marker or marker type/name used for mapping or selection, including SSR, SNP, InDel, KASP, AFLP, DArT, microsatellite markers.
   Examples: SNPs, GBM1498, SB3344.
8. CHR: chromosome, chromosome number, chromosome arm/region, linkage group, genomic region used as chromosomal location.
   Examples: Chr1, chromosome 2H, SBI-05.
9. BM: breeding, screening, sequencing, mapping, omics, statistical, transformation, or analysis method/technology.
   Examples: QTL mapping, GWAS, VIGS technology.
10. CROSS: parent/cross combination or explicit crossing expression.
    Examples: A x B, Prisma x Apex, SRN39 x Shanqui Red.
11. ABS: abiotic stress, environmental stress, chemical treatment, nutrient treatment, water/salt/heat/cold/light condition, or non-biological treatment condition.
    Examples: drought stress, LN, 30% field capacity.
12. BIS: biotic stress, disease, pest, pathogen, nematode, inoculum, race, isolate, or other biological threat.
    Examples: stem rust, southern root-knot nematodes, E. graminis."""

RELATION_GUIDE = """Allowed relation labels, typical directions, evidence, and examples:
1. CON: containment, belonging, correspondence, alias, abbreviation/full-name, scientific/common-name, apposition, or material/species membership.
   Evidence: parentheses, apposition, "belongs to", "is a", "called", abbreviation/full form, common/Latin name.
   Examples: ABA Insensitive 5 -> ABI5; JiaYan 2 -> JIA2.
2. USE: an entity uses, adopts, applies, or is analyzed/screened/mapped/transformed by a method, material, marker, or technology.
   Examples: CqBIN2 -> VIGS technology; GWAS -> SNPs.
3. HAS: an object has, shows, exhibits, possesses, or is characterized by a trait.
   Examples: JiaYan 2 -> drought-resistant cultivar; BaYou 9 -> water-sensitive cultivar.
4. AFF: directional effect, regulation, response, promotion, inhibition, sensitivity, tolerance, resistance, damage, infection, or treatment effect.
   Examples: LN -> primary and lateral root growth; FtIST1 -> salt tolerance.
5. OCI: occurrence, measurement, investigation, or treatment in a growth/development stage.
   Examples: 30% field capacity -> booting stage; drought stress -> seedling stage.
6. LOI: molecular/genetic location, mapping, linkage, association, co-localization, flanking, candidate correspondence, or molecular evidence relation.
   Examples: QGOA-2H-2 -> chromosome 2H; QTLs -> 100-seed weight."""


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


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


def record_label_counter(record):
    labels = Counter()
    for entity in record.get("entities", []):
        labels[f"ENT:{entity['label']}"] += 1
    for relation in record.get("relations", []):
        labels[f"REL:{relation['label']}"] += 1
        labels[f"PAIR:{relation['head_type']}:{relation['label']}:{relation['tail_type']}"] += 1
    if not record.get("entities"):
        labels["EMPTY:ENTITY"] += 1
    if not record.get("relations"):
        labels["EMPTY:RELATION"] += 1
    return labels


def stratified_dev_indices(records, dev_size, seed):
    rng = random.Random(seed)
    total = Counter()
    per_record = []
    for record in records:
        labels = record_label_counter(record)
        per_record.append(labels)
        total.update(labels)

    target = {key: value * dev_size / len(records) for key, value in total.items()}
    current = Counter()
    selected = []
    remaining = set(range(len(records)))

    rare_labels = {
        key
        for key, value in total.items()
        if key.startswith(("ENT:", "REL:")) and value <= 100
    }
    candidates = list(range(len(records)))
    rng.shuffle(candidates)

    for label in sorted(rare_labels, key=lambda item: total[item]):
        if len(selected) >= dev_size:
            break
        if current[label] >= max(1, round(target[label])):
            continue
        best = None
        best_score = None
        for idx in candidates:
            if idx not in remaining or per_record[idx][label] == 0:
                continue
            score = sum(max(0.0, target[k] - current[k]) * v for k, v in per_record[idx].items())
            if best is None or score > best_score:
                best = idx
                best_score = score
        if best is not None:
            selected.append(best)
            remaining.remove(best)
            current.update(per_record[best])

    while len(selected) < dev_size:
        best = None
        best_score = None
        sample = list(remaining)
        rng.shuffle(sample)
        for idx in sample[: min(len(sample), 300)]:
            score = 0.0
            for key, value in per_record[idx].items():
                if current[key] < target[key]:
                    score += (target[key] - current[key]) * value
                else:
                    score -= 0.05 * value
            score += rng.random() * 0.01
            if best is None or score > best_score:
                best = idx
                best_score = score
        selected.append(best)
        remaining.remove(best)
        current.update(per_record[best])

    return set(selected)


def simplified_entities(record):
    items = []
    seen = set()
    for entity in sorted(record.get("entities", []), key=lambda item: (item["start"], item["end"], item["label"])):
        item = {"text": record["text"][entity["start"] : entity["end"]], "label": entity["label"]}
        key = (item["text"], item["label"])
        if key in seen:
            continue
        seen.add(key)
        items.append(item)
    return items


def simplified_relations(record):
    items = []
    seen = set()
    for relation in sorted(
        record.get("relations", []),
        key=lambda item: (item["head_start"], item["tail_start"], item["label"]),
    ):
        item = {"head": relation["head"], "tail": relation["tail"], "label": relation["label"]}
        key = (item["head"], item["tail"], item["label"])
        if key in seen:
            continue
        seen.add(key)
        items.append(item)
    return items


def build_instruction(system_prompt, user_content):
    return f"{system_prompt}\n\n{user_content}"


def build_output(target):
    return json.dumps(target, ensure_ascii=False)


def build_ner_item(record, source_index):
    user = (
        "Task: identify all entity mentions in the text.\n"
        f"{GENERAL_GUIDE}\n\n{ENTITY_GUIDE}\n"
        "Output schema: {\"entities\": [{\"text\": string, \"label\": string}]}.\n"
        "The text field must be an exact substring from the input.\n\n"
        f"Text:\n{record['text']}"
    )
    target = {"entities": simplified_entities(record)}
    return {
        "id": f"ner-{source_index}",
        "stage": "ner",
        "source_index": source_index,
        "instruction": build_instruction(NER_SYSTEM_PROMPT, user),
        "output": build_output(target),
    }


def build_re_item(record, source_index):
    entities = simplified_entities(record)
    user = (
        "Task: identify semantic relations between the provided entities.\n"
        f"{GENERAL_GUIDE}\n\n{RELATION_GUIDE}\n"
        "Only use head and tail texts from the provided entity list. If there is no direct evidence, return an empty list.\n"
        "Output schema: {\"relations\": [{\"head\": string, \"tail\": string, \"label\": string}]}.\n\n"
        f"Text:\n{record['text']}\n\n"
        f"Entities:\n{json.dumps(entities, ensure_ascii=False)}"
    )
    target = {"relations": simplified_relations(record)}
    return {
        "id": f"re-{source_index}",
        "stage": "relation",
        "source_index": source_index,
        "instruction": build_instruction(RE_SYSTEM_PROMPT, user),
        "output": build_output(target),
    }


def build_joint_item(record, source_index):
    user = (
        "Task: identify entity mentions and semantic relations from the text.\n"
        f"{GENERAL_GUIDE}\n\n{ENTITY_GUIDE}\n\n{RELATION_GUIDE}\n"
        "Output schema: {\"entities\": [{\"text\": string, \"label\": string}], "
        "\"relations\": [{\"head\": string, \"tail\": string, \"label\": string}]}.\n"
        "Entity texts must be exact substrings. Relation head/tail must appear in the entities list.\n\n"
        f"Text:\n{record['text']}"
    )
    target = {"entities": simplified_entities(record), "relations": simplified_relations(record)}
    return {
        "id": f"joint-{source_index}",
        "stage": "joint",
        "source_index": source_index,
        "instruction": build_instruction(JOINT_SYSTEM_PROMPT, user),
        "output": build_output(target),
    }


def repeat_count_for_ner(record):
    labels = {entity["label"] for entity in record.get("entities", [])}
    if labels & LOW_FREQ_ENTITY_LABELS:
        return 3
    return 1


def repeat_count_for_re(record):
    rel_labels = {relation["label"] for relation in record.get("relations", [])}
    if rel_labels & LOW_FREQ_RELATION_LABELS:
        return 4
    if "LOI" in rel_labels:
        return 2
    return 1


def build_stage_dataset(records, indices, builder, repeat_fn=None):
    items = []
    for source_index in indices:
        record = records[source_index]
        repeats = repeat_fn(record) if repeat_fn is not None else 1
        for repeat_idx in range(repeats):
            item = builder(record, source_index)
            if repeats > 1:
                item["id"] = f"{item['id']}-aug{repeat_idx}"
            items.append(item)
    return items


def summarize(records):
    entity_counter = Counter()
    relation_counter = Counter()
    for record in records:
        entity_counter.update(entity["label"] for entity in record.get("entities", []))
        relation_counter.update(relation["label"] for relation in record.get("relations", []))
    return {"records": len(records), "entities": dict(entity_counter), "relations": dict(relation_counter)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", default="ours/dataset/train.json")
    parser.add_argument("--output_dir", default="ours/dataset")
    parser.add_argument("--dev_size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = load_json(args.input_file)
    output_dir = Path(args.output_dir)
    train_dir = output_dir / "train"
    dev_indices = stratified_dev_indices(records, args.dev_size, args.seed)
    train_indices = [idx for idx in range(len(records)) if idx not in dev_indices]
    dev_indices_sorted = sorted(dev_indices)

    train_records = [records[idx] for idx in train_indices]
    dev_records = [records[idx] for idx in dev_indices_sorted]

    dump_json(output_dir / "train_local.json", train_records)
    dump_json(output_dir / "dev_local.json", dev_records)
    dump_json(output_dir / "split_indices.json", {"seed": args.seed, "train_indices": train_indices, "dev_indices": dev_indices_sorted})

    ner_items = build_stage_dataset(records, train_indices, build_ner_item, repeat_count_for_ner)
    re_items = build_stage_dataset(records, train_indices, build_re_item, repeat_count_for_re)
    joint_items = build_stage_dataset(records, train_indices, build_joint_item, None)

    dump_json(train_dir / "stage1_ner_sharegpt.json", ner_items)
    dump_json(train_dir / "stage2_relation_sharegpt.json", re_items)
    dump_json(train_dir / "stage3_joint_sharegpt.json", joint_items)

    summary = {
        "source_file": str(args.input_file),
        "train_local": summarize(train_records),
        "dev_local": summarize(dev_records),
        "curriculum_files": {
            "stage1_ner_sharegpt.json": len(ner_items),
            "stage2_relation_sharegpt.json": len(re_items),
            "stage3_joint_sharegpt.json": len(joint_items),
        },
        "notes": {
            "stage1": "NER curriculum with low-frequency entity oversampling.",
            "stage2": "Relation curriculum with gold entities and low-frequency relation oversampling.",
            "stage3": "Joint extraction curriculum without low-frequency oversampling.",
        },
    }
    dump_json(output_dir / "data_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
