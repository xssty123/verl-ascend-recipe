#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann-9.3.0/share/info/ascendnpu-ir/bin/set_env.sh
set +u
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}:/usr/local/lib
source /mnt/share/z00832855/qwen4-open/qwen4-a5-zero-mismatch/scripts/env.sh
set -u

[[ $(hostname -s) == rack11os1 && -e /.dockerenv ]]
cd "$W"

mode=${1:-long_strict}
version=${2:-align64}
steps=${3:-10}
[[ $version =~ ^align[0-9]+$ && $steps =~ ^[1-9][0-9]*$ ]]
pkg=$W/staging/$version
[[ -d "$pkg" ]]

val_before=False
evidence_on=0
case "$mode" in
  numeric)      bypass=False; evidence_on=1 ;;
  long_strict)  bypass=False; evidence_on=1 ;;
  performance)  bypass=True;  evidence_on=0 ;;
  long)         bypass=True;  evidence_on=0; val_before=True ;;
  *) echo "Usage: $0 [numeric|long_strict|performance|long] [align64] [steps]" >&2; exit 64 ;;
esac

L=$(mktemp -d "$W/logs/formal-$mode-$version-$(date +%Y%m%d_%H%M%S).XXXXXX")
echo "LOG_DIR_CREATED=$L"
mkdir -p "$L"/{val,raw,cache,ckpt,evidence}

npu-smi info > "$L/npu.before"
for i in {0..7}; do grep -q "No running processes found in NPU $i *|" "$L/npu.before" || { echo "NPU $i busy"; exit 71; }; done
[[ $(grep -c 'Ascend950DT.*OK' "$L/npu.before") == 8 ]]

export RAY_TMPDIR=/proc/$$/cwd/tmp
export VLLM_CACHE_ROOT="$L/cache" VLLM_BATCH_INVARIANT=0 RAY_DEDUP_LOGS=0
export NDEVICES_PER_NODE=8 NNODES=1 FSDP_SIZE=8 EP_SIZE=8 VP_SIZE=8 GEN_TP=4 GEN_PP=1
export TRAIN_FILE="$ROOT/data/geo3k/train.parquet" TEST_FILE="$ROOT/data/geo3k/test.parquet" MODEL_PATH="$M"
export TOTAL_TRAINING_STEPS=$steps LOG_DIR="$L/raw" EXPERIMENT_NAME=qwen4-formal-$mode-$version
export TRAIN_BATCH_SIZE=16 PPO_MINI_BATCH_SIZE=16 MAX_PROMPT_LENGTH=1024 MAX_RESPONSE_LENGTH=2048 ROLLOUT_N=5 ROLLOUT_GPU_MEM_UTIL=0.5
unset Q4_CAPTURE_DIR Q4_EXACT_EVIDENCE
export PYTHONPATH="$pkg:$PYTHONPATH"
cp "$pkg/run_qwen4.sh" "$L/"
cp "$0" "$L/launch.sh"

raypath=$(python3 -B -c 'import json,os;from transformers.utils import HF_MODULES_CACHE;print(json.dumps(os.pathsep.join([HF_MODULES_CACHE,os.environ["PYTHONPATH"]])))')
args=(
  actor_rollout_ref.rollout.calculate_log_probs=True
  "algorithm.rollout_correction.bypass_mode=$bypass"
  "trainer.val_before_train=$val_before"
  "trainer.test_freq=-1"
  '+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0'
  '+ray_kwargs.ray_init.runtime_env.env_vars.USE_HUB_KERNELS="0"'
  "+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=$raypath"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT=$VLLM_CACHE_ROOT"
  "trainer.default_local_dir=$L/ckpt"
  "trainer.validation_data_dir=$L/val"
  "hydra.run.dir=$L/hydra"
)
if [[ $evidence_on == 1 ]]; then
  export Q4_EXACT_EVIDENCE="$L/evidence"
  args+=("+ray_kwargs.ray_init.runtime_env.env_vars.Q4_EXACT_EVIDENCE=$Q4_EXACT_EVIDENCE")
fi

{ date -u; hostname; python3 -V; printf '%s\n' "$PYTHONPATH"; printf '%q ' bash "$pkg/run_qwen4.sh" "${args[@]}"; echo; } > "$L/runtime"
echo "$(date -u +%FT%TZ) $L START formal-$mode-$version $steps" >> events.log
set +e
bash "$pkg/run_qwen4.sh" "${args[@]}" >"$L/stdout.log" 2>&1
rc=$?
echo "$rc" >"$L/exit"
echo "$(date -u +%FT%TZ) $L EXIT $rc" >> events.log
exit "$rc"
