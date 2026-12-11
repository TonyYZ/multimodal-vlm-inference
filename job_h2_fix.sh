#!/bin/bash
# Homogeneity2 fix (crosses, not coins): re-run the H2 clear controls for ONE model in every gesture clear-control set
# (same settings as the original runs), and its description of the two H2 paraphrase videos.
# Outputs go to tmp/h2fix/results/<set>/; they are merged into results/ locally (H2 rows replaced).
#   job_h2_fix.sh <model-id> <slug>        all 13 sets + description
#   job_h2_fix.sh <model-id> <slug> fp8    only the paraphrase (speech_text) sets the FP8 run has + description
set -euo pipefail
: "${WORK:=/store/work/users/$USER}"
cd "$WORK/multimodal-vlm-inference"
module load ffmpeg/6.1.1-gyns
source "${VLM_VENV:-/home/yzhou/venv/multimodal-vlm}/bin/activate"
export HF_HOME="$WORK/huggingface" HF_HUB_CACHE="$WORK/huggingface/hub" TORCH_HOME="$WORK/torch"
echo "Running on: $(hostname)  Start: $(date)"

model=$1; slug=$2; which=${3:-all}
STORIES="materials/stories/TSC_EXP_1_Stories - New controls.rtf"
V=tmp/h2fix/videos; O=tmp/h2fix/results
for v in original blank speech_text; do  # folders holding only the two H2 videos of each version
  src="materials/gestures/OSF Stimuli Anonymized"; [ "$v" != original ] && src=processed/gesture_versions/$v
  mkdir -p "$V/$v"
  for f in "$src"/Homogeneity2_*.mp4; do ln -sf "$PWD/$f" "$V/$v/"; done
done

rate() { set_name=$1; version=$2; shift 2
  echo "=== $set_name"
  python -u code/test_gesture_omni.py --model-id "$model" --stories "$STORIES" --video-dir "$V/$version" \
    --statement-types clear_true clear_false --output "$O/$set_name/${slug}_ratings.jsonl" "$@"
}
rate clear_controls_speech_text speech_text
rate clear_controls_speech_text_three-point speech_text --prompt-variant three-point
rate clear_controls_speech_text_likely speech_text --prompt-variant likely
rate clear_controls_speech_text_truefalse speech_text --prompt-variant truefalse
if [ "$which" != fp8 ]; then
  rate clear_controls original
  rate clear_controls_blank blank
  rate clear_controls_native_fps original --fps 0
  rate clear_controls_blank_native_fps blank --fps 0
  rate clear_controls_speech_text_native_fps speech_text --fps 0
  rate clear_controls_speech_text_fps6 speech_text --fps 6
  rate clear_controls_speech_text_fps12 speech_text --fps 12
  rate clear_controls_no_mask_note original --no-mask-note
  rate clear_controls_no_mask_note_native_fps original --no-mask-note --fps 0
fi
echo "=== describe speech_text"
python -u code/test_gesture_omni.py --model-id "$model" --task describe --video-dir "$V/speech_text" \
  --output "$O/descriptions_speech_text/${slug}_descriptions.jsonl"
echo "End: $(date)"
