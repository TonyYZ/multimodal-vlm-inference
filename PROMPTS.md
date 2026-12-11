# Prompts

Every prompt the models (and the gpt-4.1-mini judge) receive, verbatim. `<video>` marks where the
video is inserted and `"<statement>"` the statement being rated. The exact prompt of every run is
also saved in each output row (field `content`, or `conversation` for gesture).

If you change a prompt in the code, update this file too.

## What humans saw (animation)

> Watch the following video:
> `<video>`
> To what degree do you infer the following?
> **`<statement>`**
> [slider, no labels, no number shown]

---

## 1. Inference ratings: animation

Defined in `code/feed_experiment.py` (`OLD_PROMPT_INTRO`, `RATING_PROMPTS`, `sequence_content`).

### Old prompt (`--old-prompt`, before 2026-11-13)

```
<video>
Based on the full sequence above, including the written text and the visual events, to what degree does the video suggest the following statement?

"<statement>"

Answer with a single integer from 0 to 100.
0 = not suggested at all.
100 = very strongly suggested.
Output only the number.
```

Results: `results/animation/inference/ratings/` (greedy; `*_T1_n99.jsonl` = sampled).

### Current prompt, v2 (default, `--prompt-variant v2`): human wording

```
Watch the following video.
<video>
To what degree do you infer the following?

"<statement>"

Answer with a single integer from 0 to 100.
0 = not suggested at all.
100 = very strongly suggested.
Output only the number.
```

Results: `results/animation/inference/ratings/prompt_v2/`.

### Prompt robustness check (2026-11-20)

Same as v2 except the question line and scale labels.

**A′: `--prompt-variant nolabels`** (human wording, no scale labels, like the human slider)

```
Watch the following video.
<video>
To what degree do you infer the following?

"<statement>"

Answer with a single integer from 0 to 100.
Output only the number.
```

**B: `--prompt-variant likely`** (likelihood)

```
Watch the following video.
<video>
How likely is it that the following is true?

"<statement>"

Answer with a single integer from 0 to 100.
0 = certainly false.
100 = certainly true.
Output only the number.
```

Results: `results/animation/inference/ratings/prompt_nolabels/` and `prompt_likely/` (pure video, T=1, 22 samples).

In split mode, `<video>` is the slides given in order as text and short clips; in pure-text mode, the slides as text
(then there is no "Watch the following video." line).

## 2. Inference ratings: gesture

Defined in `code/test_gesture_omni.py` (`build_conversation`, `rating_prompt`, `OLD_RATING_INTRO`).
Every gesture prompt starts with this system message:

```
You are a multimodal assistant. Answer using only the provided video, including visible gestures and spoken content. The video shows a person speaking and making hand gestures. The blur over the person's face is an anonymization mask. Do not infer hidden facial details.
```

### Old prompt (`--old-prompt`; the main greedy gesture runs)

```
<video with audio>
To what degree do the video and audio together suggest the following statement?

"<statement>"

Answer with a single integer from 0 to 100.
0 = not suggested at all.
100 = very strongly suggested.
Output only the number.
```

### Current prompt (default)

```
Watch the following video.
<video with audio>
To what degree do you infer the following?

"<statement>"

Answer with a single integer from 0 to 100.
0 = not suggested at all.
100 = very strongly suggested.
Output only the number.
```

Sampled results: `results/gesture/inference/ratings_T1_n99/` (old) and `ratings_T1_n99/prompt_v2/` (current).

`--no-mask-note` (2026-11-24) drops the last two sentences of the system message (prompt version suffix
`-no-mask-note`); results in `results/gesture/inference/clear_controls_no_mask_note/`.

## 3. Inference ratings: emoji

Set per item in `code/prepare_emoji_pilot.py` (`RATING_INTRO`); no lead-in line.

```
<emoji-text material>
Based only on the emoji-text material above, to what degree does it suggest the following statement?

"<statement>"

Answer with a single integer from 0 to 100.
0 = not suggested at all.
100 = very strongly suggested.
Output only the number.
```

## 4. Clear true / false controls (sanity checks)

Same prompts as the inference ratings above (animation: current v2, pure video; gesture: current), with the
control statements in place of `<statement>`. The statements are in
`code/task_statements_clear_controls.json` (animation) and `code/gesture_statements_clear_controls.json` (gesture),
both written by `code/extract_clear_controls.py`.

The gesture controls were also run on two edited versions of each video (`code/make_gesture_versions.py`), with the
same prompt: `blank` (each gesture replaced by the frozen frame before it) and `speech_text` (the same frozen frame
with the gesture's words on screen, e.g. "turn the wheel").

The animation controls were run the same way on two edited versions (`code/make_animation_versions.py`, pure video):
`paraphrase` (each animation slide replaced by a text slide with what it means in the story, e.g. "punch the bag
once", in the slides' own font) and `blank` (an empty slide). Results: `results/animation/inference/clear_controls_{paraphrase,blank}/`.

### Ceiling / floor prompt search (2026-12-08)

On the versions with the meaning in words (animation `paraphrase`, gesture `speech_text`), the clear controls with
three more rating prompts (`--prompt-variant`, in both `code/feed_experiment.py` and `code/test_gesture_omni.py`).
Same frame as v2; only the question line and scale labels change:
```
Watch the following video.
<video>
<question>

"<statement>"

Answer with a single integer from 0 to 100.
<labels>
Output only the number.
```

| Variant | Question | Labels |
|---|---|---|
| `v2` (default) | To what degree do you infer the following? | 0 = not suggested at all. / 100 = very strongly suggested. |
| `likely` | How likely is it that the following is true? | 0 = certainly false. / 100 = certainly true. |
| `truefalse` | Based on the video, is the following statement true or false? | 0 = definitely false. / 100 = definitely true. |
| `three-point` | To what degree do you infer the following? | 0 = the video shows that it is false. / 50 = the video does not say. / 100 = the video shows that it is true. |
| `according` | According to the video, is the following true? | 0 = no. / 100 = yes. |
| `extremes` | Based on the video, is the following statement true or false? | 100 = true. / 0 = false. / Use a number in between only if the video does not make it clear. |
| `repeat` | Is the following true, according to the video? | 0 = false. / 100 = true. — and instead of "Output only the number.": "First write down what the video says, word for word. Then, on the last line, write only the number." (`--max-new-tokens 512`) |

`according`, `extremes` and `repeat` were added on 2026-12-10 (`submit_prompt_sweep2.sh`, gpu-p3 only, so without
Qwen2.5-VL-32B, Qwen3.8-27B and bf16 Qwen3-Omni-30B). For `repeat` the score is the number on the last line or at the
end of the answer; a model is left out of a variant when under 90% of its answers give a usable number.

Results: `results/animation/inference/clear_controls_paraphrase_<variant>/` and
`results/gesture/inference/clear_controls_speech_text_<variant>/`; plotted by `code/plot_prompt_sweep.py`.

Qwen3-Omni-30B ran the sweep (all four variants, plus its version descriptions) in 8-bit FP8 (`OMNI_FP8=1`,
`submit_omni30b_fp8.sh`) on one 48 GB L40S, files `qwen__qwen3-omni-30b-a3b-instruct-fp8_*`, shown as
`Qwen3-Omni-30B-A3B-FP8`. On v2 it matches its bf16 run on 45/48 (animation) and 63/72 (gesture) items.

## 5. Gesture magnitude (sanity checks)

From `processed/gesture_magnitude/manifest.csv`; same system message as gesture ratings.

Single clip:
```
Watch the following video.
<silent clip>
This clip shows a silent hand gesture. Does the hand movement go only partway, or all the way? Answer with exactly one of: partway, all the way.
```

Side by side:
```
Watch the following video.
<two silent clips side by side>
This video shows two clips side by side, one on the left and one on the right. Each shows a silent hand gesture. In which clip does the hand movement go further? Answer with exactly one word: left or right.
```

### Open-ended side by side (`--task difference`, 2026-11-24)

From `processed/pair_difference/manifest.csv` (`code/make_difference_pairs.py`): the 16 gesture pairs above, plus
12 animation pairs (the final animation of each scalar-implicature animation, target vs control, e.g. 1 flash vs
many, both left/right orders, silent soundtrack). Answers are graded by the pair-difference judge (section 7).
Generic system message, since the pairs include animations:
```
You are a multimodal assistant. Answer using only the provided video.
```
```
Watch the following video.
<two clips side by side>
This video shows two clips side by side, one on the left and one on the right. What is the difference between the two clips? Answer in one or two sentences.
```
The six video-only models get the 12 animation pairs with the same user message and no system message
(`code/describe_materials.py --task difference --input-mode pure-video --max-new-tokens 128`).

### Extent question (`--task extent`, 2026-11-25)

The 16 gesture pairs only, with the dimension named but not the answer; same system message as gesture ratings;
graded by the pair-difference judge (section 7). Results: `results/gesture/perception/extent/`.
```
Watch the following video.
<two silent clips side by side>
This video shows two clips side by side, one on the left and one on the right. Each shows a silent hand gesture. How do the two hand movements differ in how far they go? Answer in one or two sentences.
```

The magnitude and difference checks were also rerun with only the frame rate changed (same prompts): 10 fps
(`*_fps10/`) and each video's own frame rate, rounded (`--fps 0`, `*_native_fps/`: 24, 25 or 30 fps).

## 6. Perception (sanity checks)

Animation: defined in `code/describe_materials.py`. Gesture: `code/test_gesture_omni.py`.

### Slide-by-slide description, v5 (`--task describe`)

```
Here's a video with several slides.
<video>
Describe each slide in words. For each slide, start the sentence with Slide X (the number of the slide).
```

Split: first line is "Here's a story shown as several slides, given in order as text and short video clips."
Pure text: "Here's a story shown as several slides, given as text."
`--slide-count` (version `5-count`, Gemma rerun only) replaces "several" by the number of slides.
The older v4 prompt (scaffolded JSON timeline) is only in git history and in the `content` field of
`results/animation/perception/descriptions/v4_rerun/`.
The same v5 prompt describes the `paraphrase` and `blank` versions (section 4):
`results/animation/perception/descriptions/versions/<version>/`.

### Gesture description (`--task describe`, version `gesture-simple-1-mask-note`, 2026-12-08)

Same system message as gesture ratings; run on the original, `blank` and `speech_text` versions
(`results/gesture/perception/descriptions_versions/<version>/`).
```
Here's a video of a person telling a story.
<video with audio>
Write down what the person says and describe each hand gesture in words, in the order they happen.
```
It replaced a long prompt asking for a JSON timeline (`gesture-av-2-mask-note`; in git history, results in
`results/gesture/perception/descriptions_versions_json_prompt/`).

### Sentence transcription (Yair's prompt, `--task sentences`)

```
<video>
You are given a video with text and drawings that convey <n> sentences. Your task is to output the text for these <n> sentences as closely as possible to the video's content. Output only this and nothing more.
```

## 7. Judge prompts (temperature 0)

Defined in `code/judge_descriptions.py` (gpt-4.1-mini). `<gold>` is the story's slide list from `processed/animation_gold_descriptions.json`
("Slide 1: <text>", "Slide 3: Animation: <description>", ...).

### Description judge, v5

```
Here is the correct description of a story shown as several slides, taken from the experiment materials:

<gold>

Here is a model's description of the same slides:

<model response>

How well does the model's description match the correct description?
Answer with a single integer from 0 to 100.
0 = does not match at all.
100 = matches perfectly.
Output only the number.
```

For the animation `paraphrase` and `blank` versions (`code/judge_version_descriptions.py`), each animation slide in
`<gold>` becomes "Slide 3: Text: punch the bag once" or "Slide 3: Blank slide".

### Gesture description judge (`code/judge_version_descriptions.py`, version `gesture-3`)

`<gold>` is the story script from `TSC_EXP_1_Stories.rtf` with each gesture replaced by what the version shows:
`[silent hand gesture depicting 'turn the wheel']` (original), `[the speaker holds still while the words 'turn the
wheel' appear on screen]` (speech_text) or `[the speaker holds still]` (blank).
```
Here is the correct description of a video in which a person tells a story. The spoken words are written out; text in square brackets describes what the person does at that point:

<gold>

Here is a model's description of the same video:

<model response>

How well does the model's description match the correct description?
Answer with a single integer from 0 to 100.
0 = does not match at all.
100 = matches perfectly.
Output only the number.
```

### Sentence-transcription judge

```
Here is a story shown in a video as several slides, taken from the experiment materials. Text slides show the words on screen. Animation slides are drawings that complete the sentence before them:

<gold>

Here is a model's attempt to write out the story's sentences:

<model response>

How well does the model's version match the story, including what the animations convey?
Answer with a single integer from 0 to 100.
0 = does not match at all.
100 = matches perfectly.
Output only the number.
```

### Pair-difference judge (`code/judge_differences.py`)

`<truth>` is the true difference from the pair manifest, e.g. "In the right clip the hands lift a bar all the way
(completely); in the left clip they lift a bar only partway." or "The left clip shows 1 flash in the center of the
screen; the right clip shows 16 flashes in a horizontal row." Only `correct` counts as correct.

Version 3 (current), graded by gpt-4.1 (not gpt-4.1-mini). Version 1 lacked the "Judge the meaning" sentence
and version 2 the "Extra or inexact details" sentence; both versions marked clearly correct answers as wrong.
```
Two clips were shown side by side, one on the left and one on the right. The true difference between them is:

<truth>

A model was asked what the difference between the two clips is. It answered:

<model response>

Does the model's answer state this difference? Judge the meaning, not the wording: for example, saying that one
person's movement goes further, higher or is completed while the other's stops short, or that one clip shows one
object and the other several, states the difference even without naming the object (wheel, bar, flash, swirl).
Extra or inexact details (an approximate count, a guess at what the object is, other features) do not make the
answer wrong as long as it states this difference.
Answer with exactly one word:
correct = it states this difference with the left and right clips the right way round
reversed = it states this difference but with the left and right clips swapped
wrong = it does not state this difference (it describes another difference, or says there is none)
```
