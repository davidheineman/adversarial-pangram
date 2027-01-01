#!/usr/bin/env bash
# usage: sbatch datagen_token_multi.sh ROUNDS SHARD [SHARD ...]   (several shards share one GPU: it only runs RoBERTa)
set -uo pipefail
rounds=$1; shift
echo "[$(date -Is)] job=${SLURM_JOB_ID:-local} host=$(hostname) rounds=$rounds shards=$*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
/nlp/scr/dhei/pangram/venv-ap/bin/python -c "import torch; assert torch.cuda.is_available(), 'no usable GPU'" || exit 1
pids=()
for shard in "$@"; do
  SLURM_ARRAY_TASK_ID=$shard bash /nlp/scr/dhei/pangram/jobs/datagen_token.sh "$rounds" \
    > "/nlp/scr/dhei/pangram/logs/token-shard-$shard-r$rounds.out" 2>&1 &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit $status
