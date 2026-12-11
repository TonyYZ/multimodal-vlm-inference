#!/bin/bash -l
# Homogeneity2 fix: one job per gesture model, chained (one at a time) on gpu-p3. See job_h2_fix.sh.
# bf16 Qwen3-Omni-30B is not re-run: it needs an H100 (gpu-p2, drained); its FP8 run is.
cd /store/work/users/yzhou/multimodal-vlm-inference
PREV=""
chain() {
  id=$(sbatch --parsable ${PREV:+--dependency=afterany:$PREV} "$@") && PREV=$id && echo "$id ${1#--job-name=}"
}
BASE=(--partition=gpu-p3 --gres=gpu:1 --cpus-per-task=4 --time=04:00:00 --output=logs/%x-%j.log)
ENV=ALL,HF_HUB_OFFLINE=1,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
chain --job-name=h2fix-omni3b "${BASE[@]}" --mem=64G --export=$ENV job_h2_fix.sh Qwen/Qwen2.5-Omni-3B qwen__qwen2.5-omni-3b
chain --job-name=h2fix-omni7b "${BASE[@]}" --mem=64G --export=$ENV job_h2_fix.sh Qwen/Qwen2.5-Omni-7B qwen__qwen2.5-omni-7b
chain --job-name=h2fix-gemma "${BASE[@]}" --mem=64G --export=$ENV job_h2_fix.sh google/gemma-4-12B-it google__gemma-4-12b-it
chain --job-name=h2fix-minicpm "${BASE[@]}" --mem=64G --export=$ENV,VLM_VENV=$WORK/venvs/minicpmo45 \
  job_h2_fix.sh openbmb/MiniCPM-o-4_5 openbmb__minicpm-o-4_5
chain --job-name=h2fix-omni30b-fp8 "${BASE[@]}" --mem=56G --export=$ENV,OMNI_FP8=1 \
  job_h2_fix.sh Qwen/Qwen3-Omni-30B-A3B-Instruct qwen__qwen3-omni-30b-a3b-instruct-fp8 fp8
