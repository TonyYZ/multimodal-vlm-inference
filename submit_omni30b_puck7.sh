#!/bin/bash -l
# The 11 Qwen3-Omni-30B jobs (prompt sweep + version descriptions) that failed on gpu-p1: split across two A40s the
# mixture-of-experts model hits a cross-GPU device error. Rerun on ONE H100 on puck7 (gpu-p2), where it ran before,
# ONE AT A TIME (each job waits for the previous one).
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
SLURM=(--partition=gpu-p2 --nodelist=puck7 --gres=gpu:1 --mem=128G --export=ALL,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
m="omni30b qwen__qwen3-omni-30b-a3b-instruct Qwen/Qwen3-Omni-30B-A3B-Instruct"
gsweep $m; asweep $m; gdesc $m; adesc $m
