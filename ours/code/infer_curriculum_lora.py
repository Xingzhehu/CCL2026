import argparse
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


GENERAL_GUIDE = """General extraction rules:
1. Extract only mentions that literally appear in the input text. Do not translate, normalize, rewrite, or add external knowledge.
2. Entity boundaries should be minimal but complete. Include necessary modifiers when they define the biological meaning, e.g. "drought-resistant cultivar" rather than only "drought-resistant" when the full phrase is annotated as a trait.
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

JOINT_SYSTEM_PROMPT = (
    "You are an information extraction model for agricultural breeding literature. "
    "Identify entity mentions and semantic relations from the input text. Return JSON only. "
    "Relations must use entity texts that are present in the entities list."
)


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def build_instruction(text):
    return (
        f"{JOINT_SYSTEM_PROMPT}\n\n"
        "Task: identify entity mentions and semantic relations from the text.\n"
        f"{GENERAL_GUIDE}\n\n{ENTITY_GUIDE}\n\n{RELATION_GUIDE}\n"
        "Output schema: {\"entities\": [{\"text\": string, \"label\": string}], "
        "\"relations\": [{\"head\": string, \"tail\": string, \"label\": string}]}.\n"
        "Entity texts must be exact substrings. Relation head/tail must appear in the entities list.\n\n"
        f"Text:\n{text}"
    )


def build_messages(text):
    return [{"role": "user", "content": build_instruction(text)}]


def extract_first_json_object(text):
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def parse_generation(text):
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```[a-zA-Z0-9]*\s*", "", candidate)
        candidate = re.sub(r"\s*```$", "", candidate)
    json_text = extract_first_json_object(candidate)
    if json_text is None:
        return {"entities": [], "relations": []}, False
    try:
        parsed = json.loads(json_text)
    except json.JSONDecodeError:
        return {"entities": [], "relations": []}, False
    if not isinstance(parsed, dict):
        return {"entities": [], "relations": []}, False
    entities = parsed.get("entities", [])
    relations = parsed.get("relations", [])
    if not isinstance(entities, list):
        entities = []
    if not isinstance(relations, list):
        relations = []
    return {"entities": entities, "relations": relations}, True


def load_tokenizer(model_name_or_path, adapter_path=None):
    tokenizer_source = adapter_path if adapter_path and (Path(adapter_path) / "tokenizer.json").exists() else model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def build_prompts(tokenizer, texts):
    prompts = []
    for text in texts:
        messages = build_messages(text)
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = build_instruction(text) + "\n\nOutput:"
        prompts.append(prompt)
    return prompts


def load_hf_model(model_name_or_path, adapter_path, torch_dtype):
    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=dtype_map[torch_dtype],
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    return model


def infer_hf(args, records):
    tokenizer = load_tokenizer(args.model_name_or_path, args.adapter_path)
    model = load_hf_model(args.model_name_or_path, args.adapter_path, args.torch_dtype)
    predictions = []
    raw_generations = []

    for start in range(0, len(records), args.batch_size):
        batch = records[start : start + args.batch_size]
        prompts = build_prompts(tokenizer, [record["text"] for record in batch])
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_length,
        )
        device = next(model.parameters()).device
        encoded = {key: value.to(device) for key, value in encoded.items()}
        input_width = encoded["input_ids"].shape[1]
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        decoded = tokenizer.batch_decode(generated[:, input_width:], skip_special_tokens=True)
        for offset, (record, generation) in enumerate(zip(batch, decoded), start=start):
            parsed, ok = parse_generation(generation)
            predictions.append({"text": record["text"], **parsed})
            raw_generations.append({"source_index": offset, "text": record["text"], "raw_response": generation, "parsed": ok})
        print(f"infer progress: {min(start + len(batch), len(records))}/{len(records)}", flush=True)

    return predictions, raw_generations


def infer_vllm(args, records):
    from peft import PeftConfig
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tokenizer = load_tokenizer(args.model_name_or_path, args.adapter_path)
    prompts = build_prompts(tokenizer, [record["text"] for record in records])
    llm = LLM(
        model=args.model_name_or_path,
        tokenizer=args.model_name_or_path,
        enable_lora=True,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype={"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[args.torch_dtype],
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=max(args.vllm_max_model_len, args.max_length + args.max_new_tokens),
        trust_remote_code=True,
    )
    sampling_params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, skip_special_tokens=True)
    lora_name = PeftConfig.from_pretrained(args.adapter_path).base_model_name_or_path or "mgbie_lora"
    lora_request = LoRARequest(lora_name, 1, args.adapter_path)
    outputs = llm.generate(prompts, sampling_params, lora_request=lora_request)

    predictions = []
    raw_generations = []
    for idx, (record, output) in enumerate(zip(records, outputs)):
        generation = output.outputs[0].text if output.outputs else ""
        parsed, ok = parse_generation(generation)
        predictions.append({"text": record["text"], **parsed})
        raw_generations.append({"source_index": idx, "text": record["text"], "raw_response": generation, "parsed": ok})
    return predictions, raw_generations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", default="ours/dataset/dev_local.json")
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--adapter_path", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--raw_output_file")
    parser.add_argument("--engine", choices=["hf", "vllm"], default="hf")
    parser.add_argument("--torch_dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--max_samples", type=int)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--vllm_max_model_len", type=int, default=4096)
    args = parser.parse_args()

    records = load_json(args.input_file)
    if args.max_samples is not None:
        records = records[: args.max_samples]

    if args.engine == "hf":
        predictions, raw_generations = infer_hf(args, records)
    else:
        predictions, raw_generations = infer_vllm(args, records)

    dump_json(args.output_file, predictions)
    if args.raw_output_file:
        dump_json(args.raw_output_file, raw_generations)
    print(json.dumps({"records": len(predictions), "output_file": args.output_file}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
