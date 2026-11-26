#!/usr/bin/env bash
# Single-node colocated Qwen3-8B Dense GRPO. Sizes count logical devices.
set -euo pipefail
mode=${1:---show-config}
: "${MODEL_PATH:?local Qwen3 checkpoint}" "${TRAIN_FILE:?GSM8K train parquet}" "${TEST_FILE:?GSM8K test parquet}"
# Ray visibility policy is supplied by the deployment.
devices=${DEVICES:?set the number of assigned logical devices}
tp=${TP:-4}
pp=${PP:-1}
rollout_tp=${ROLLOUT_TP:-$tp}
batch=${BATCH:-8}
response=${MAX_RESPONSE_LENGTH:-2048}
prompt=${MAX_PROMPT_LENGTH:-512}
steps=${STEPS:-1}
for value in "$devices" "$tp" "$pp" "$rollout_tp" "$batch" "$prompt" "$response" "$steps"; do
  [[ $value =~ ^[1-9][0-9]*$ ]] || { echo "Expected positive integer sizes." >&2; exit 2; }
done
max_len=${ROLLOUT_MAX_LEN:-$((prompt + response))}
[[ $max_len =~ ^[1-9][0-9]*$ ]] || { echo "Invalid rollout length." >&2; exit 2; }
if (( 8 % tp || 8 % rollout_tp || 36 % pp || devices % (tp * pp) || devices % rollout_tp )); then
  echo "Topology requires whole KV groups, equal PP stages and complete replicas." >&2
  exit 2
fi
dp=$((devices / (tp * pp)))
if (( batch % dp || max_len < prompt + response )); then
  echo "Check batch divisibility by DP and rollout token budget." >&2
  exit 2
fi
args=(
  --config-name=ppo_megatron_trainer
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False
  "data.train_files=$TRAIN_FILE" "data.val_files=$TEST_FILE"
  "data.train_batch_size=$batch" "data.max_prompt_length=$prompt" "data.max_response_length=$response"
  "actor_rollout_ref.model.path=$MODEL_PATH"
  actor_rollout_ref.actor.strategy=megatron actor_rollout_ref.ref.strategy=megatron
  actor_rollout_ref.actor.megatron.use_mbridge=True
  actor_rollout_ref.actor.megatron.tensor_model_parallel_size=$tp
  actor_rollout_ref.ref.megatron.tensor_model_parallel_size=$tp
  actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=$pp
  actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=$pp
  actor_rollout_ref.actor.ppo_mini_batch_size=$batch actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
  actor_rollout_ref.actor.optim.lr=5e-7 actor_rollout_ref.actor.use_kl_loss=True
  actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.kl_loss_type=low_var_kl
  actor_rollout_ref.actor.use_torch_compile=False actor_rollout_ref.ref.use_torch_compile=False
  "actor_rollout_ref.rollout.max_model_len=$max_len" actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n=2
  actor_rollout_ref.rollout.tensor_model_parallel_size=$rollout_tp actor_rollout_ref.rollout.enforce_eager=True
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
  trainer.device=npu trainer.nnodes=1 trainer.n_gpus_per_node=$devices trainer.val_before_train=False
  "trainer.total_training_steps=$steps" trainer.save_freq=1 trainer.test_freq=-1 'trainer.logger=["console"]'
)
case "$mode" in
  --show-config) args+=(--cfg job) ;;
  --train) args+=("trainer.default_local_dir=$(mktemp -d "$PWD/release-grpo.XXXXXX")") ;;
  *) echo "Choose --show-config or --train" >&2; exit 2 ;;
esac
exec python3 -m verl.trainer.main_ppo "${args[@]}"
