from __future__ import annotations

import argparse
import csv
import json
import re
import traceback
from pathlib import Path

import feed_experiment as feed


PROMPT_VERSION = "5"

# Pure video: the whole story is one video of slides. Split: the same slides are given in order as
# text and short video clips, so the wording names both.
DESCRIPTION_PROMPTS = {
    "pure-video": "Here's a video with several slides.",
    "split": "Here's a story shown as several slides, given in order as text and short video clips.",
    "pure-text": "Here's a story shown as several slides, given as text.",
}
DESCRIPTION_INSTRUCTION = (
    "Describe each slide in words. For each slide, start the sentence with "
    "Slide X (the number of the slide)."
)
# Yair's transcription check: write out the sentences that the text and drawings convey.
SENTENCE_PROMPT_VERSION = "sentences-1"
SENTENCE_PROMPT = (
    "You are given a video with text and drawings that convey {n} sentences. Your task is to output the "
    "text for these {n} sentences as closely as possible to the video's content. Output only this and nothing more."
)
GOLD = feed.PROJECT_ROOT / "processed" / "animation_gold_descriptions.json"
# Open-ended side-by-side check (the animation pairs of test_gesture_omni.py --task difference), for video-only models.
DIFFERENCE_PROMPT_VERSION = "pair-difference-1"
DIFFERENCE_MANIFEST = feed.PROJECT_ROOT / "processed" / "pair_difference" / "manifest.csv"


def sentence_count(gold: dict) -> int:
    """Sentences in the story text; one the animation completes ("He was able to...") counts once."""
    return len(re.split(r"(?<=[.!?])\s+", " ".join(s.strip() for s in gold["text_segments"]).strip()))


def default_output_path(model_id: str, input_mode: str, task: str = "describe") -> Path:
    if task == "difference":  # next to the omni models' answers, where judge_differences.py reads them
        return feed.PROJECT_ROOT / "results" / "gesture" / "perception" / "difference" / f"{feed.model_slug(model_id)}_difference.jsonl"
    mode = input_mode.replace("-", "_")
    folder = "descriptions" if task == "describe" else "sentences"
    return (
        feed.PROJECT_ROOT / "results" / "animation" / "perception"
        / folder
        / f"{feed.model_slug(model_id)}_{mode}_{folder}.jsonl"
    )


def description_content(sequence: dict, input_mode: str, task: str = "describe", gold: dict | None = None,
                        slide_count: bool = False) -> list[dict]:
    if task == "difference":
        return [{"type": "text", "text": "Watch the following video."},
                {"type": "video", "video": sequence["source_video"], "fps": 3.0, "max_pixels": 307200},
                {"type": "text", "text": sequence["question"]}]
    stem = re.split(r"[\\/]", sequence["source_video"])[-1].rsplit(".", 1)[0]
    if task == "sentences":
        prompt = SENTENCE_PROMPT.format(n=sentence_count(gold[stem]))
        return [*sequence[feed.CONTENT_FIELD[input_mode]], {"type": "text", "text": prompt}]
    intro = DESCRIPTION_PROMPTS[input_mode]
    if slide_count:  # "several slides" -> "5 slides" (number of slides in the story)
        intro = intro.replace("several", str(len(gold[stem]["timeline"])))
    return [
        {"type": "text", "text": intro},
        *sequence[feed.CONTENT_FIELD[input_mode]],
        {"type": "text", "text": DESCRIPTION_INSTRUCTION},
    ]


def validate_media(sequences: list[dict], runner: str, input_mode: str, task: str, gold: dict, slide_count: bool = False) -> None:
    missing: list[str] = []
    for sequence in sequences:
        for item in feed.content_for_runner(description_content(sequence, input_mode, task, gold, slide_count), runner):
            if item.get("type") == "video" and not Path(item["video"]).exists():
                missing.append(item["video"])
    if missing:
        sample = "\n".join(sorted(set(missing))[:20])
        raise FileNotFoundError(f"Missing video files:\n{sample}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask a VLM to describe each material slide by slide."
    )
    parser.add_argument("--model-id", default=feed.DEFAULT_MODEL_ID)
    parser.add_argument(
        "--runner",
        choices=("auto", "qwen25", "qwen2", "qwen3", "gemma4", "qwen_omni", "minicpmo"),
        default="auto",
    )
    parser.add_argument("--sequence-index", type=Path, default=feed.SEQUENCE_INDEX)
    parser.add_argument(
        "--input-mode",
        choices=feed.INPUT_MODES,
        default="split",
    )
    parser.add_argument("--task", choices=("describe", "sentences", "difference"), default="describe",
                        help="describe: slide-by-slide description; sentences: write out the story's sentences; "
                             "difference: what differs between the two animation clips side by side.")
    parser.add_argument("--slide-count", action="store_true",
                        help="describe: state the number of slides instead of 'several' (prompt version 5-count).")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--print-sequences", action="store_true")
    parser.add_argument("--print-video-shapes", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--validate-media", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runner = feed.resolve_runner(args.model_id, args.runner)
    feed.validate_supported_model(args.model_id, runner)
    output_path = args.output or default_output_path(args.model_id, args.input_mode, args.task)
    prompt_version = {"describe": PROMPT_VERSION + ("-count" if args.slide_count else ""),
                      "sentences": SENTENCE_PROMPT_VERSION, "difference": DIFFERENCE_PROMPT_VERSION}[args.task]
    gold = {row["task_name"]: row for row in json.loads(GOLD.read_text(encoding="utf-8"))}

    if args.task == "difference":
        with DIFFERENCE_MANIFEST.open(encoding="utf-8") as f:
            sequences = [{"source_video": row["video"], "question": row["question"], "statement_type": row["trial"]}
                         for row in csv.DictReader(f) if row["trial"] == "animation"]
    else:
        sequences = feed.load_jsonl(args.sequence_index)
    if args.limit is not None:
        sequences = sequences[: args.limit]
    if not sequences:
        raise FileNotFoundError(f"No sequences found in {args.sequence_index}")

    print(f"Found {len(sequences)} sequence(s).")
    print(f"Input mode: {args.input_mode}")
    print(f"Task: {args.task}, prompt version: {prompt_version}")
    if args.validate_media:
        validate_media(sequences, runner, args.input_mode, args.task, gold, args.slide_count)
    if args.validate_only:
        print("Validation passed.")
        return

    print(f"Loading model: {args.model_id} [{runner}]")
    model, processor = feed.load_model(args.model_id, runner)
    print("CUDA available:", feed.torch.cuda.is_available())
    from omni_runners import check_on_gpu

    check_on_gpu(model)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for sequence in sequences:
            source_video = sequence["source_video"]
            print(f"Running: {source_video}")
            content = description_content(sequence, args.input_mode, args.task, gold, args.slide_count)
            if args.print_sequences:
                preview = {
                    "source_video": source_video,
                    "runner": runner,
                    "input_mode": args.input_mode,
                    "content": feed.content_for_runner(content, runner),
                }
                print(json.dumps(preview, ensure_ascii=False, indent=2))

            try:
                response = feed.run_one_sequence(
                    model=model,
                    processor=processor,
                    content=content,
                    runner=runner,
                    max_new_tokens=args.max_new_tokens,
                    print_video_shapes=args.print_video_shapes,
                )
                record = {
                    "model": args.model_id,
                    "runner": runner,
                    "source_video": source_video,
                    "input_mode": args.input_mode,
                    "task": args.task,
                    "statement_type": sequence.get("statement_type"),
                    "prompt_version": prompt_version,
                    "max_new_tokens": args.max_new_tokens,
                    "content": feed.content_for_runner(content, runner),
                    "response": response,
                }
                preview = response[:500]
                print(f"Output preview ({len(preview)}/{len(response)} characters): {preview}")
            except Exception as exc:
                record = {
                    "model": args.model_id,
                    "runner": runner,
                    "source_video": source_video,
                    "input_mode": args.input_mode,
                    "task": args.task,
                    "prompt_version": prompt_version,
                    "error": repr(exc),
                }
                print(f"Error on {source_video}: {exc}")
                traceback.print_exc()

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            print("-" * 80)

    print(f"Wrote descriptions to {output_path}")


if __name__ == "__main__":
    main()
