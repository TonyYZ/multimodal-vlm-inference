#!/bin/bash -l
# Resubmit the puck7 (gpu-p2) jobs, now on gpu-p1, of submit_perception_versions.sh and submit_prompt_sweep.sh that were cancelled
# on 2026-12-08, ONE AT A TIME: each job waits for the previous one (afterany), so we hold at most one GPU on puck7.
# (The two failed MiniCPM gesture jobs were resumed separately on gpu-p1/p3: 95641, 95642.)
cd /store/work/users/yzhou/multimodal-vlm-inference
STORIES="materials/stories/TSC_EXP_1_Stories - New controls.rtf"
AD=results/animation/perception/descriptions/versions; GD=results/gesture/perception/descriptions_versions
PREV=""
chain() {  # sbatch with a dependency on the previous job of the chain
  id=$(sbatch --parsable ${PREV:+--dependency=afterany:$PREV} "$@") && PREV=$id && echo "$id ${1#--job-name=}"
}
gdesc() { name=$1; slug=$2; model=$3
  for v in original blank speech_text; do
    dir="materials/gestures/OSF Stimuli Anonymized"; [ $v != original ] && dir=processed/gesture_versions/$v
    chain --job-name=pdesc-g$v-$name --output=logs/%x-%j.log --time=03:00:00 "${SLURM[@]}" job_omni.sh \
      --model-id "$model" --task describe --video-dir "$dir" --resume --output $GD/$v/${slug}_descriptions.jsonl
  done
}
gsweep() { name=$1; slug=$2; model=$3
  for p in likely truefalse three-point; do
    chain --job-name=psw-g$p-$name --output=logs/%x-%j.log --time=03:00:00 "${SLURM[@]}" job_omni.sh \
      --model-id "$model" --prompt-variant $p --stories "$STORIES" --video-dir processed/gesture_versions/speech_text \
      --statement-types clear_true clear_false --resume --output results/gesture/inference/clear_controls_speech_text_$p/${slug}_ratings.jsonl
  done
}
asweep() { name=$1; slug=$2; model=$3
  for p in likely truefalse three-point; do
    chain --job-name=psw-a$p-$name --output=logs/%x-%j.log --time=02:00:00 "${SLURM[@]}" job_model.sh "$model" \
      --input-mode pure-video --sequence-index processed/animation_versions/paraphrase/index.jsonl --prompt-variant $p \
      --statements code/task_statements_clear_controls.json --statement-types clear_true clear_false \
      --allow-missing-statements --resume --output results/animation/inference/clear_controls_paraphrase_$p/${slug}_pure_video_ratings.jsonl
  done
}
adesc() { name=$1; slug=$2; model=$3
  for v in paraphrase blank; do
    chain --job-name=pdesc-$v-$name --output=logs/%x-%j.log --time=02:00:00 "${SLURM[@]}" job_describe.sh "$model" \
      --input-mode pure-video --sequence-index processed/animation_versions/$v/index.jsonl \
      --output $AD/$v/${slug}_pure_video_descriptions.jsonl
  done
}
# gpu-p2 (puck7, H100 80 GB) is drained: run on gpu-p1 (puck6, A40 48 GB) instead; the three large models get
# two A40s (device_map="auto" splits them), the others one.
use() { case $1 in qwen25vl32b|qwen38|omni30b) g=2; mem=128G;; *) g=1; mem=64G;; esac
  SLURM=(--partition=gpu-p1 --gres=gpu:$g --mem=$mem --export=ALL,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True); }
for m in "omni3b qwen__qwen2.5-omni-3b Qwen/Qwen2.5-Omni-3B" "omni7b qwen__qwen2.5-omni-7b Qwen/Qwen2.5-Omni-7B" \
         "gemma google__gemma-4-12b-it google/gemma-4-12B-it" "omni30b qwen__qwen3-omni-30b-a3b-instruct Qwen/Qwen3-Omni-30B-A3B-Instruct"; do
  use $m; gsweep $m
done
for m in "qwen25vl32b qwen__qwen2.5-vl-32b-instruct Qwen/Qwen2.5-VL-32B-Instruct" "qwen38 qwen__qwen3.8-27b Qwen/Qwen3.8-27B" \
         "omni30b qwen__qwen3-omni-30b-a3b-instruct Qwen/Qwen3-Omni-30B-A3B-Instruct"; do
  use $m; asweep $m
done
for m in "omni3b qwen__qwen2.5-omni-3b Qwen/Qwen2.5-Omni-3B" "omni7b qwen__qwen2.5-omni-7b Qwen/Qwen2.5-Omni-7B" \
         "gemma google__gemma-4-12b-it google/gemma-4-12B-it" "omni30b qwen__qwen3-omni-30b-a3b-instruct Qwen/Qwen3-Omni-30B-A3B-Instruct"; do
  use $m; gdesc $m
done
for m in "qwen25vl32b qwen__qwen2.5-vl-32b-instruct Qwen/Qwen2.5-VL-32B-Instruct" "qwen38 qwen__qwen3.8-27b Qwen/Qwen3.8-27B" \
         "omni30b qwen__qwen3-omni-30b-a3b-instruct Qwen/Qwen3-Omni-30B-A3B-Instruct"; do
  use $m; adesc $m
done
