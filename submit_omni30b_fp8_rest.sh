#!/bin/bash -l
# The 5 Qwen3-Omni-30B FP8 jobs that did not run (Hugging Face lookup failures), one at a time on puck8.
cd /store/work/users/yzhou/multimodal-vlm-inference
S=(--partition=gpu-p3 --gres=gpu:1 --mem=56G --output=logs/%x-%j.log
   --export=ALL,OMNI_FP8=1,HF_HUB_OFFLINE=1,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
M=Qwen/Qwen3-Omni-30B-A3B-Instruct; slug=qwen__qwen3-omni-30b-a3b-instruct-fp8
PREV=""
chain() { id=$(sbatch --parsable ${PREV:+--dependency=afterany:$PREV} "$@") && PREV=$id && echo "$id ${1#--job-name=}"; }
chain --job-name=pdesc-gspeech_text-omni30b-fp8 --time=03:00:00 "${S[@]}" job_omni.sh --model-id $M --task describe \
  --video-dir processed/gesture_versions/speech_text --resume \
  --output results/gesture/perception/descriptions_versions/speech_text/${slug}_descriptions.jsonl
for v in paraphrase blank; do
  chain --job-name=pdesc-$v-omni30b-fp8 --time=02:00:00 "${S[@]}" job_describe.sh $M --input-mode pure-video \
    --sequence-index processed/animation_versions/$v/index.jsonl \
    --output results/animation/perception/descriptions/versions/$v/${slug}_pure_video_descriptions.jsonl
done
chain --job-name=psw-gv2-omni30b-fp8 --time=03:00:00 "${S[@]}" job_omni.sh --model-id $M \
  --stories "materials/stories/TSC_EXP_1_Stories - New controls.rtf" --video-dir processed/gesture_versions/speech_text \
  --statement-types clear_true clear_false --resume \
  --output results/gesture/inference/clear_controls_speech_text/${slug}_ratings.jsonl
chain --job-name=psw-av2-omni30b-fp8 --time=02:00:00 "${S[@]}" job_model.sh $M --input-mode pure-video \
  --sequence-index processed/animation_versions/paraphrase/index.jsonl --statements code/task_statements_clear_controls.json \
  --statement-types clear_true clear_false --allow-missing-statements --resume \
  --output results/animation/inference/clear_controls_paraphrase/${slug}_pure_video_ratings.jsonl
