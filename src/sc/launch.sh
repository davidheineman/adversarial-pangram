#!/usr/bin/env bash
set -euo pipefail

host=${PANGRAM_SSH:-sc}
account=${PANGRAM_SLURM_ACCOUNT:-miso}
[[ "$account" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
remote=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 "$host")
project=/nlp/u/dhei/pangram
logs=/nlp/scr/dhei/pangram/logs
partitions=sphinx,sphinx-lo,jag-standard,miso,miso-lo,jag-lo,sc-loprio
sbatch="sbatch --parsable --account=$account --chdir=$project --output=$logs/%x-%A_%a.out"
gpu="--partition=$partitions --gres=gpu:1 --cpus-per-task=4 --mem=16G"
cuda='ampere|ada|hopper|blackwell|turing'
read_credentials='while IFS= read -r -d "" item; do export "$item"; done;'

credentials() {
  # Keep secrets off argv and disk. Send only the latest interactive-shell values
  # over SSH and into Slurm's job environment; startup banners go to stderr.
  env -u WANDB_API_KEY zsh -ic '
    set +x
    [[ -n "$TINKER_API_KEY" ]] || exit 1
    if [[ "$1" == dpo && -z "$WANDB_API_KEY" ]]; then exit 1; fi
    printf "%s\0" "TINKER_API_KEY=$TINKER_API_KEY" "HF_TOKEN=$HF_TOKEN" >&3
    if [[ "$1" == dpo ]]; then printf "%s\0" "WANDB_API_KEY=$WANDB_API_KEY" >&3; fi
  ' zsh "$1" 3>&1 1>&2
}

case "${1:-}" in
  dpo|dpo-full|dpo-best-pilot)
    run_name=${2:-inkling-mini-128-3ep}
    [[ "$run_name" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || { echo "Invalid DPO run name" >&2; exit 2; }
    job_name=pangram-dpo
    if [[ -n "${2:-}" ]]; then job_name=$run_name; fi
    dependency=
    mode=dpo
    walltime=03:00:00
    if [[ "$1" != dpo || -n "${3:-}" ]]; then
      [[ -n "${2:-}" ]] || { echo "Full DPO requires a run name" >&2; exit 2; }
      if [[ -n "${3:-}" ]]; then
        [[ "$3" =~ ^[0-9]+$ ]] || { echo "Invalid summary job ID" >&2; exit 2; }
        dependency="--dependency=afterok:$3 --kill-on-invalid-dep=yes"
      fi
      mode=dpo-full
      walltime=10:00:00
      if [[ "$1" == dpo-best-pilot ]]; then
        mode=dpo-best-pilot
        walltime=03:00:00
      fi
    fi
    credentials dpo | "${remote[@]}" "bash -c '$read_credentials test -n \"\$TINKER_API_KEY\" && test -n \"\$WANDB_API_KEY\" && exec $sbatch $gpu --constraint=\"\$1\" --export=ALL $dependency --job-name=$job_name --time=$walltime src/sc/job.sh $mode $run_name' bash '$cuda'"
    ;;
  dpo-eval)
    dependency=${2:-}
    [[ "$dependency" =~ ^[0-9]+$ ]] || { echo "dpo-eval requires the training job ID" >&2; exit 2; }
    credentials dpo | "${remote[@]}" "bash -c '$read_credentials test -n \"\$TINKER_API_KEY\" && test -n \"\$WANDB_API_KEY\" && exec $sbatch $gpu --constraint=\"\$1\" --export=ALL --dependency=afterok:$dependency --kill-on-invalid-dep=yes --job-name=pangram-dpo-eval --time=00:20:00 src/sc/job.sh dpo-eval' bash '$cuda'"
    ;;
  datagen)
    workers=${2:-32}
    predecessor=${3:-}
    [[ "$workers" =~ ^[1-9][0-9]{0,2}$ ]] && (( workers <= 352 )) || exit 2
    dependency=
    if [[ -n "$predecessor" ]]; then
      [[ "$predecessor" =~ ^[0-9]+$ ]] || exit 2
      dependency="--dependency=afterany:$predecessor"
    fi
    walltime=08:00:00
    if (( workers >= 64 )); then walltime=03:00:00; fi
    array=$(credentials datagen | "${remote[@]}" "bash -c '$read_credentials test -n \"\$TINKER_API_KEY\" && exec $sbatch $gpu --constraint=\"\$1\" $dependency --export=ALL --job-name=pangram-datagen --time=$walltime --array=0-3 src/sc/job.sh datagen $workers' bash '$cuda'")
    echo "datagen $array"
    summary=$("${remote[@]}" "$sbatch --partition=$partitions --cpus-per-task=2 --mem=8G --time=00:30:00 --dependency=afterok:${array%%;*} --kill-on-invalid-dep=yes --job-name=pangram-summary src/sc/job.sh summarize")
    echo "summary $summary"
    ;;
  summarize)
    "${remote[@]}" "$sbatch --partition=$partitions --cpus-per-task=4 --mem=8G --time=00:30:00 --job-name=pangram-summary src/sc/job.sh summarize"
    ;;
  publish)
    dependency=${2:-}
    [[ "$dependency" =~ ^[0-9]+$ ]] || { echo "publish requires the summary job ID" >&2; exit 2; }
    zsh -ic 'set +x; [[ -n "$HF_TOKEN" ]] || exit 1; printf "%s\0" "HF_TOKEN=$HF_TOKEN" >&3' 3>&1 1>&2 |
      "${remote[@]}" "bash -c '$read_credentials test -n \"\$HF_TOKEN\" && exec $sbatch --partition=$partitions --export=ALL --cpus-per-task=2 --mem=4G --time=00:30:00 --dependency=afterok:$dependency --kill-on-invalid-dep=yes --job-name=pangram-publish src/sc/job.sh publish'"
    ;;
  status)
    "${remote[@]}" 'squeue --me -o "%.22i %.16P %.22j %.10T %.10M %R"'
    ;;
  *)
    echo "usage: $0 {dpo [RUN_NAME]|dpo-full RUN_NAME [SUMMARY_JOB_ID]|dpo-best-pilot RUN_NAME [SUMMARY_JOB_ID]|dpo-eval TRAIN_JOB_ID|datagen [WORKERS_PER_SHARD [PRIOR_ARRAY_ID]]|summarize|publish SUMMARY_JOB_ID|status}" >&2
    exit 2
    ;;
esac
