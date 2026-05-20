#!/usr/bin/env bash
set -euo pipefail

# Generate a submission-ready JSON for dataset/test_A.json with the final
# curriculum LoRA checkpoint.
#
# Example:
#   MODEL_NAME_OR_PATH=/data/share/Qwen2.5-7B-Instruct bash ours/code/predict_test_a_submit.sh
#
# Main output:
#   ours/outputs/curriculum_lora/eval_test_A/stage3_joint/submit.json

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-/data/share/Qwen2.5-7B-Instruct}"

TEST_FILE="${TEST_FILE:-${PROJECT_DIR}/dataset/test_A.json}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${PROJECT_DIR}/ours/outputs/curriculum_lora}"
ADAPTER_PATH="${ADAPTER_PATH:-${CHECKPOINT_ROOT}/stage3_joint}"
OUT_DIR="${OUT_DIR:-${CHECKPOINT_ROOT}/eval_test_A/stage3_joint}"

ENGINE="${ENGINE:-hf}"
TORCH_DTYPE="${TORCH_DTYPE:-bf16}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MAX_LENGTH="${MAX_LENGTH:-2048}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-4096}"
MAX_SAMPLES="${MAX_SAMPLES:-}"

PRED_FILE="${OUT_DIR}/test_A_predictions.json"
RAW_FILE="${OUT_DIR}/test_A_raw_generations.json"
SUBMIT_FILE="${OUT_DIR}/submit.json"
STATS_FILE="${OUT_DIR}/normalization_stats.json"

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

require_file "${TEST_FILE}"
require_dir "${ADAPTER_PATH}"
mkdir -p "${OUT_DIR}"

INFER_ARGS=(
  --input_file "${TEST_FILE}"
  --model_name_or_path "${MODEL_NAME_OR_PATH}"
  --adapter_path "${ADAPTER_PATH}"
  --output_file "${PRED_FILE}"
  --raw_output_file "${RAW_FILE}"
  --engine "${ENGINE}"
  --torch_dtype "${TORCH_DTYPE}"
  --batch_size "${BATCH_SIZE}"
  --max_length "${MAX_LENGTH}"
  --max_new_tokens "${MAX_NEW_TOKENS}"
  --tensor_parallel_size "${TENSOR_PARALLEL_SIZE}"
  --gpu_memory_utilization "${GPU_MEMORY_UTILIZATION}"
  --vllm_max_model_len "${VLLM_MAX_MODEL_LEN}"
)

if [[ -n "${MAX_SAMPLES}" ]]; then
  INFER_ARGS+=(--max_samples "${MAX_SAMPLES}")
fi

echo "[INFO] Input: ${TEST_FILE}"
echo "[INFO] Adapter: ${ADAPTER_PATH}"
echo "[INFO] Output directory: ${OUT_DIR}"

"${PYTHON_BIN}" "${PROJECT_DIR}/ours/code/infer_curriculum_lora.py" "${INFER_ARGS[@]}"

"${PYTHON_BIN}" "${PROJECT_DIR}/ours/code/normalize_curriculum_predictions.py" \
  --input_file "${TEST_FILE}" \
  --pred_file "${PRED_FILE}" \
  --output_file "${SUBMIT_FILE}" \
  --stats_file "${STATS_FILE}"

echo
echo "[OK] Submission JSON: ${SUBMIT_FILE}"
echo "[OK] Raw generations: ${RAW_FILE}"
echo "[OK] Normalization stats: ${STATS_FILE}"
