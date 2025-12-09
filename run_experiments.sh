
## Usage:
## bash run_experiments.sh

set -e

DATA_DIR="./asl-alphabet"
CHECKPOINT_DIR="checkpoints_30"
NUM_EPOCHS=30

echo "============================================================"
echo "Phase 1 Experiments - 30 Epoch Runs"
echo "Data dir      : ${DATA_DIR}"
echo "Checkpoint dir: ${CHECKPOINT_DIR}"
echo "Epochs        : ${NUM_EPOCHS}"
echo "============================================================"
echo

## Activate conda environment if available
if command -v conda >/dev/null 2>&1; then
  echo "Activating conda environment '429_env'..."
  conda activate 429_env || {
    echo "Warning: Failed to activate '429_env'. Make sure it's active before running."
  }
else
  echo "Warning: 'conda' command not found. Make sure your environment is activated."
fi

mkdir -p "${CHECKPOINT_DIR}"

echo "------------------------------------------------------------"
echo "Training T-A (head-only, 30 epochs)"
echo "------------------------------------------------------------"
python train.py \
  --policy T-A \
  --data_dir "${DATA_DIR}" \
  --num_epochs "${NUM_EPOCHS}" \
  --checkpoint_dir "${CHECKPOINT_DIR}"

echo "------------------------------------------------------------"
echo "Training T-B (last block, 30 epochs)"
echo "------------------------------------------------------------"
python train.py \
  --policy T-B \
  --data_dir "${DATA_DIR}" \
  --num_epochs "${NUM_EPOCHS}" \
  --checkpoint_dir "${CHECKPOINT_DIR}"

echo "------------------------------------------------------------"
echo "Training S-A (from scratch, 30 epochs)"
echo "------------------------------------------------------------"
python train.py \
  --policy S-A \
  --data_dir "${DATA_DIR}" \
  --num_epochs "${NUM_EPOCHS}" \
  --checkpoint_dir "${CHECKPOINT_DIR}"

echo "------------------------------------------------------------"
echo "Training T-C (progressive from T-B best, 30 epochs)"
echo "------------------------------------------------------------"
python train.py \
  --policy T-C \
  --data_dir "${DATA_DIR}" \
  --num_epochs "${NUM_EPOCHS}" \
  --checkpoint_dir "${CHECKPOINT_DIR}" \
  --load_from "${CHECKPOINT_DIR}/policy_T-B_best.pth"

echo
echo "============================================================"
echo "All training runs completed."
echo "Checkpoints and histories are in: ${CHECKPOINT_DIR}"
echo "You can now run plots/evaluation with:"
echo "  python main.py --data_dir ${DATA_DIR} --checkpoint_dir ${CHECKPOINT_DIR} --results_dir results_30 --skip_training"
echo "============================================================"


