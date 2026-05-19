#!/usr/bin/env bash
set -euo pipefail

# Curriculum LoRA training for CCL2026-MGBIE Track B.
#
# Stages:
#   1) NER curriculum:        2 epochs, lr 1e-4
#   2) Relation curriculum:   3 epochs, lr 8e-5, initialized from stage 1 adapter
#   3) Joint curriculum:      2 epochs, lr 5e-5, initialized from stage 2 adapter
#
# The three stage output directories are kept as the three checkpoints:
#   ours/outputs/curriculum_lora/stage1_ner
#   ours/outputs/curriculum_lora/stage2_relation
#   ours/outputs/curriculum_lora/stage3_joint

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

LLAMAFACTORY_CLI="${LLAMAFACTORY_CLI:-llamafactory-cli}"
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-/data/share/Qwen2.5-7B-Instruct}"

DATASET_DIR="${DATASET_DIR:-${PROJECT_DIR}/ours/dataset}"
TRAIN_DATA_DIR="${DATASET_DIR}/train"
WORK_DIR="${WORK_DIR:-${PROJECT_DIR}/ours/code/generated_llamafactory}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_DIR}/ours/outputs/curriculum_lora}"

NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"

PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-8}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"
CUTOFF_LEN="${CUTOFF_LEN:-2048}"
PREPROCESSING_NUM_WORKERS="${PREPROCESSING_NUM_WORKERS:-8}"

LORA_RANK="${LORA_RANK:-32}"
LORA_ALPHA="${LORA_ALPHA:-64}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"

mkdir -p "${WORK_DIR}" "${OUTPUT_ROOT}"

require_file() {
  local path="$1"
  if [[ ! -f "${path}" ]]; then
    echo "[ERROR] Missing required file: ${path}" >&2
    exit 1
  fi
}

require_file "${TRAIN_DATA_DIR}/stage1_ner_sharegpt.json"
require_file "${TRAIN_DATA_DIR}/stage2_relation_sharegpt.json"
require_file "${TRAIN_DATA_DIR}/stage3_joint_sharegpt.json"

DATASET_INFO="${DATASET_DIR}/dataset_info.json"
cat > "${DATASET_INFO}" <<'JSON'
{
  "mgbie_stage1_ner": {
    "file_name": "train/stage1_ner_sharegpt.json",
    "columns": {
      "prompt": "instruction",
      "response": "output"
    }
  },
  "mgbie_stage2_relation": {
    "file_name": "train/stage2_relation_sharegpt.json",
    "columns": {
      "prompt": "instruction",
      "response": "output"
    }
  },
  "mgbie_stage3_joint": {
    "file_name": "train/stage3_joint_sharegpt.json",
    "columns": {
      "prompt": "instruction",
      "response": "output"
    }
  }
}
JSON

write_config() {
  local config_file="$1"
  local dataset_name="$2"
  local output_dir="$3"
  local learning_rate="$4"
  local epochs="$5"
  local adapter_path="${6:-}"

  cat > "${config_file}" <<YAML
model_name_or_path: ${MODEL_NAME_OR_PATH}
stage: sft
do_train: true
finetuning_type: lora
lora_target: all
lora_rank: ${LORA_RANK}
lora_alpha: ${LORA_ALPHA}
lora_dropout: ${LORA_DROPOUT}

bf16: true
cutoff_len: ${CUTOFF_LEN}
overwrite_cache: true
preprocessing_num_workers: ${PREPROCESSING_NUM_WORKERS}

dataset_dir: ${DATASET_DIR}
dataset: ${dataset_name}
template: qwen

output_dir: ${output_dir}
logging_steps: 10
save_strategy: "no"
save_only_model: true
overwrite_output_dir: true
plot_loss: false
report_to: none

per_device_train_batch_size: ${PER_DEVICE_TRAIN_BATCH_SIZE}
gradient_accumulation_steps: ${GRADIENT_ACCUMULATION_STEPS}
learning_rate: ${learning_rate}
num_train_epochs: ${epochs}
lr_scheduler_type: cosine
warmup_ratio: 0.03
YAML

  if [[ -n "${adapter_path}" ]]; then
    cat >> "${config_file}" <<YAML
adapter_name_or_path: ${adapter_path}
YAML
  fi
}

run_stage() {
  local name="$1"
  local config="$2"
  echo
  echo "[INFO] ===== Training ${name} ====="
  echo "[INFO] Config: ${config}"
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  FORCE_TORCHRUN=1 \
  NNODES=1 \
  NPROC_PER_NODE="${NPROC_PER_NODE}" \
  MASTER_ADDR="${MASTER_ADDR}" \
  MASTER_PORT="${MASTER_PORT}" \
  "${LLAMAFACTORY_CLI}" train "${config}"
}

STAGE1_DIR="${OUTPUT_ROOT}/stage1_ner"
STAGE2_DIR="${OUTPUT_ROOT}/stage2_relation"
STAGE3_DIR="${OUTPUT_ROOT}/stage3_joint"

STAGE1_CONFIG="${WORK_DIR}/stage1_ner.yaml"
STAGE2_CONFIG="${WORK_DIR}/stage2_relation.yaml"
STAGE3_CONFIG="${WORK_DIR}/stage3_joint.yaml"

write_config "${STAGE1_CONFIG}" "mgbie_stage1_ner" "${STAGE1_DIR}" "1.0e-4" "2"
write_config "${STAGE2_CONFIG}" "mgbie_stage2_relation" "${STAGE2_DIR}" "8.0e-5" "3" "${STAGE1_DIR}"
write_config "${STAGE3_CONFIG}" "mgbie_stage3_joint" "${STAGE3_DIR}" "5.0e-5" "2" "${STAGE2_DIR}"

run_stage "stage 1 / NER" "${STAGE1_CONFIG}"
run_stage "stage 2 / relation" "${STAGE2_CONFIG}"
run_stage "stage 3 / joint" "${STAGE3_CONFIG}"

MANIFEST="${OUTPUT_ROOT}/checkpoints.json"
cat > "${MANIFEST}" <<JSON
{
  "model_name_or_path": "${MODEL_NAME_OR_PATH}",
  "dataset_dir": "${DATASET_DIR}",
  "stage_checkpoints": {
    "stage1_ner": "${STAGE1_DIR}",
    "stage2_relation": "${STAGE2_DIR}",
    "stage3_joint": "${STAGE3_DIR}"
  },
  "configs": {
    "stage1_ner": "${STAGE1_CONFIG}",
    "stage2_relation": "${STAGE2_CONFIG}",
    "stage3_joint": "${STAGE3_CONFIG}"
  }
}
JSON

echo
echo "[OK] Curriculum training finished."
echo "[OK] Stage checkpoints:"
echo "  stage1: ${STAGE1_DIR}"
echo "  stage2: ${STAGE2_DIR}"
echo "  stage3: ${STAGE3_DIR}"
echo "[OK] Manifest: ${MANIFEST}"
