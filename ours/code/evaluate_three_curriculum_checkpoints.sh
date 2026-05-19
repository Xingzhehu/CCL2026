#!/usr/bin/env bash
set -euo pipefail

# One-command evaluation for the three curriculum checkpoints.
#
# It evaluates:
#   1) ours/outputs/curriculum_lora/stage1_ner
#   2) ours/outputs/curriculum_lora/stage2_relation
#   3) ours/outputs/curriculum_lora/stage3_joint
#
# Each checkpoint is evaluated with the same end-to-end joint extraction prompt,
# so stage1/stage2 scores are diagnostic and stage3 is the main final score.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-/data/share/Qwen2.5-7B-Instruct}"

GOLD_FILE="${GOLD_FILE:-${PROJECT_DIR}/ours/dataset/dev_local.json}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${PROJECT_DIR}/ours/outputs/curriculum_lora}"
EVAL_ROOT="${EVAL_ROOT:-${CHECKPOINT_ROOT}/eval_dev}"

ENGINE="${ENGINE:-hf}"
TORCH_DTYPE="${TORCH_DTYPE:-bf16}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MAX_LENGTH="${MAX_LENGTH:-2048}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-4096}"

mkdir -p "${EVAL_ROOT}"

require_file() {
  local path="$1"
  if [[ ! -f "${path}" ]]; then
    echo "[ERROR] Missing required file: ${path}" >&2
    exit 1
  fi
}

require_dir() {
  local path="$1"
  if [[ ! -d "${path}" ]]; then
    echo "[ERROR] Missing required directory: ${path}" >&2
    exit 1
  fi
}

require_file "${GOLD_FILE}"
require_dir "${CHECKPOINT_ROOT}/stage1_ner"
require_dir "${CHECKPOINT_ROOT}/stage2_relation"
require_dir "${CHECKPOINT_ROOT}/stage3_joint"

run_one() {
  local name="$1"
  local adapter_path="$2"
  local out_dir="${EVAL_ROOT}/${name}"
  mkdir -p "${out_dir}"

  local pred_file="${out_dir}/dev_predictions.json"
  local raw_file="${out_dir}/dev_raw_generations.json"
  local metrics_file="${out_dir}/dev_metrics.json"
  local normalized_file="${out_dir}/dev_predictions_normalized.json"

  echo
  echo "[INFO] ===== Evaluating ${name} ====="
  echo "[INFO] Adapter: ${adapter_path}"

  "${PYTHON_BIN}" "${PROJECT_DIR}/ours/code/infer_curriculum_lora.py" \
    --input_file "${GOLD_FILE}" \
    --model_name_or_path "${MODEL_NAME_OR_PATH}" \
    --adapter_path "${adapter_path}" \
    --output_file "${pred_file}" \
    --raw_output_file "${raw_file}" \
    --engine "${ENGINE}" \
    --torch_dtype "${TORCH_DTYPE}" \
    --batch_size "${BATCH_SIZE}" \
    --max_length "${MAX_LENGTH}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --tensor_parallel_size "${TENSOR_PARALLEL_SIZE}" \
    --gpu_memory_utilization "${GPU_MEMORY_UTILIZATION}" \
    --vllm_max_model_len "${VLLM_MAX_MODEL_LEN}"

  "${PYTHON_BIN}" "${PROJECT_DIR}/ours/code/evaluate_curriculum_predictions.py" \
    --gold_file "${GOLD_FILE}" \
    --pred_file "${pred_file}" \
    --metrics_file "${metrics_file}" \
    --normalized_output_file "${normalized_file}"
}

run_one "stage1_ner" "${CHECKPOINT_ROOT}/stage1_ner"
run_one "stage2_relation" "${CHECKPOINT_ROOT}/stage2_relation"
run_one "stage3_joint" "${CHECKPOINT_ROOT}/stage3_joint"

SUMMARY_JSON="${EVAL_ROOT}/summary.json"
SUMMARY_TSV="${EVAL_ROOT}/summary.tsv"

"${PYTHON_BIN}" - "${EVAL_ROOT}" "${SUMMARY_JSON}" "${SUMMARY_TSV}" <<'PY'
import json
import sys
from pathlib import Path

eval_root = Path(sys.argv[1])
summary_json = Path(sys.argv[2])
summary_tsv = Path(sys.argv[3])
stages = ["stage1_ner", "stage2_relation", "stage3_joint"]

summary = {}
for stage in stages:
    metrics_path = eval_root / stage / "dev_metrics.json"
    with metrics_path.open("r", encoding="utf-8") as f:
        metrics = json.load(f)
    summary[stage] = {
        "total_score": metrics["total_score"],
        "entity_score": metrics["entity"]["score"],
        "entity_precision": metrics["entity"]["precision"],
        "entity_recall": metrics["entity"]["recall"],
        "entity_f1": metrics["entity"]["f1"],
        "relation_score": metrics["relation"]["score"],
        "relation_precision": metrics["relation"]["precision"],
        "relation_recall": metrics["relation"]["recall"],
        "relation_f1": metrics["relation"]["f1"],
    }

with summary_json.open("w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

headers = [
    "stage",
    "total_score",
    "entity_score",
    "entity_precision",
    "entity_recall",
    "entity_f1",
    "relation_score",
    "relation_precision",
    "relation_recall",
    "relation_f1",
]
with summary_tsv.open("w", encoding="utf-8") as f:
    f.write("\t".join(headers) + "\n")
    for stage in stages:
        row = [stage] + [f"{summary[stage][key]:.6f}" for key in headers[1:]]
        f.write("\t".join(row) + "\n")

print(json.dumps(summary, ensure_ascii=False, indent=2))
print(f"[OK] Summary JSON: {summary_json}")
print(f"[OK] Summary TSV: {summary_tsv}")
PY

echo
echo "[OK] Three-checkpoint evaluation finished."
