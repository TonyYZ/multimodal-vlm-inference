#!/bin/bash -l
# Second ceiling / floor prompt search on the paraphrase clear controls (according, extremes, repeat; see
# RATING_PROMPTS). ONE job at a time on gpu-p3, after the jobs already queued. Models that need an H100 (gpu-p2,
# drained) are left out: Qwen2.5-VL-32B, Qwen3.8-27B and bf16 Qwen3-Omni-30B (its FP8 run is included).
#   bash submit_prompt_sweep2.sh <job id to wait for>
cd /store/work/users/yzhou/multimodal-vlm-inference
STORIES="materials/stories/TSC_EXP_1_Stories - New controls.rtf"
PREV=$1
chain() {
  id=$(sbatch --parsable ${PREV:+--dependency=afterany:$PREV} "$@") && PREV=$id && echo "$id ${1#--job-name=}"
}
tokens() { [ $1 = repeat ] && echo "--max-new-tokens 512"; }
gest() { name=$1; slug=$2; model=$3
  for p in repeat according extremes; do
    chain --job-name=psw2-g$p-$name --output=logs/%x-%j.log --time=03:00:00 "${SLURM[@]}" job_omni.sh \
      --model-id "$model" --prompt-variant $p $(tokens $p) --stories "$STORIES" --video-dir processed/gesture_versions/speech_text \
      --statement-types clear_true clear_false --resume --output results/gesture/inference/clear_controls_speech_text_$p/${slug}_ratings.jsonl
  done
}
anim() { name=$1; slug=$2; model=$3
  for p in repeat according extremes; do
    chain --job-name=psw2-a$p-$name --output=logs/%x-%j.log --time=02:00:00 "${SLURM[@]}" job_model.sh "$model" \
      --input-mode pure-video --sequence-index processed/animation_versions/paraphrase/index.jsonl --prompt-variant $p $(tokens $p) \
      --statements code/task_statements_clear_controls.json --statement-types clear_true clear_false \
      --allow-missing-statements --resume --output results/animation/inference/clear_controls_paraphrase_$p/${slug}_pure_video_ratings.jsonl
  done
}
ENV=ALL,HF_HUB_OFFLINE=1,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SLURM=(--partition=gpu-p3 --gres=gpu:1 --mem=64G --export=$ENV)
gest omni7b qwen__qwen2.5-omni-7b Qwen/Qwen2.5-Omni-7B
gest omni3b qwen__qwen2.5-omni-3b Qwen/Qwen2.5-Omni-3B
gest gemma google__gemma-4-12b-it google/gemma-4-12B-it
anim omni7b qwen__qwen2.5-omni-7b Qwen/Qwen2.5-Omni-7B
anim omni3b qwen__qwen2.5-omni-3b Qwen/Qwen2.5-Omni-3B
anim gemma google__gemma-4-12b-it google/gemma-4-12B-it
anim qwen25vl3b qwen__qwen2.5-vl-3b-instruct Qwen/Qwen2.5-VL-3B-Instruct
anim qwen25vl7b qwen__qwen2.5-vl-7b-instruct Qwen/Qwen2.5-VL-7B-Instruct
anim qwen3vl2b qwen__qwen3-vl-2b-instruct Qwen/Qwen3-VL-2B-Instruct
anim qwen3vl8b qwen__qwen3-vl-8b-instruct Qwen/Qwen3-VL-8B-Instruct
SLURM=(--partition=gpu-p3 --gres=gpu:1 --mem=64G --export=$ENV,VLM_VENV=$WORK/venvs/minicpmo45)
gest minicpmo openbmb__minicpm-o-4_5 openbmb/MiniCPM-o-4_5
anim minicpmo openbmb__minicpm-o-4_5 openbmb/MiniCPM-o-4_5
SLURM=(--partition=gpu-p3 --gres=gpu:1 --mem=56G --export=$ENV,OMNI_FP8=1)
gest omni30b-fp8 qwen__qwen3-omni-30b-a3b-instruct-fp8 Qwen/Qwen3-Omni-30B-A3B-Instruct
anim omni30b-fp8 qwen__qwen3-omni-30b-a3b-instruct-fp8 Qwen/Qwen3-Omni-30B-A3B-Instruct
