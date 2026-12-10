"""Judge the open-ended pair-difference answers (test_gesture_omni.py --task difference) with an OpenAI model.

Each answer is compared with the true difference from processed/pair_difference/manifest.csv and labelled
correct (names the difference on the right sides), reversed (names it with left and right swapped) or wrong.
Reuses judgments whose model answer is unchanged. Needs OPENAI_API_KEY.
Writes results/gesture/perception/difference/judgments.jsonl.
"""
import csv
import json
from pathlib import Path

from judge_descriptions import judge_with_openai

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results" / "gesture" / "perception" / "difference"
MANIFEST = ROOT / "processed" / "pair_difference" / "manifest.csv"
OUTPUT = FOLDER / "judgments.jsonl"
JUDGE_MODEL = "gpt-4.1"  # gpt-4.1-mini marked clearly correct answers ("1 flame vs several") as wrong
PROMPT_VERSION = "3"
PROMPT = """Two clips were shown side by side, one on the left and one on the right. The true difference between them is:

{truth}

A model was asked what the difference between the two clips is. It answered:

{response}

Does the model's answer state this difference? Judge the meaning, not the wording: for example, saying that one
person's movement goes further, higher or is completed while the other's stops short, or that one clip shows one
object and the other several, states the difference even without naming the object (wheel, bar, flash, swirl).
Extra or inexact details (an approximate count, a guess at what the object is, other features) do not make the
answer wrong as long as it states this difference.
Answer with exactly one word:
correct = it states this difference with the left and right clips the right way round
reversed = it states this difference but with the left and right clips swapped
wrong = it does not state this difference (it describes another difference, or says there is none)"""


def main():
    with MANIFEST.open(encoding="utf-8") as f:
        truth = {Path(row["video"]).name: row["answer"] for row in csv.DictReader(f)}
    previous = {}
    if OUTPUT.exists():
        previous = {(r["model"], r["video"], r["response"], r.get("prompt_version"), r.get("judge_model")): r
                    for r in map(json.loads, OUTPUT.open(encoding="utf-8"))}
    judged = []
    for path in sorted(p for p in FOLDER.glob("*.jsonl") if p != OUTPUT):  # one answer file per model
        rows = {}
        for row in map(json.loads, path.open(encoding="utf-8")):
            if row.get("response", "").strip():
                rows[Path(row["source_video"].replace("\\", "/")).name] = row  # last answer per video
        for video, row in rows.items():
            key = (row["model"], video, row["response"], PROMPT_VERSION, JUDGE_MODEL)
            if key in previous and previous[key]["label"] in ("correct", "reversed", "wrong"):
                judged.append(previous[key])
                continue
            raw = judge_with_openai(JUDGE_MODEL, PROMPT.format(truth=truth[video], response=row["response"]))
            label = raw.strip().strip(".").lower()
            judged.append(dict(model=row["model"], video=video, trial=row["statement_type"], truth=truth[video],
                               response=row["response"], label=label, judge_model=JUDGE_MODEL, prompt_version=PROMPT_VERSION))
            print(f"{row['model']:35s} {video[:60]:60s} {label}")
    with OUTPUT.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in judged)
    print(f"Wrote {len(judged)} judgments to {OUTPUT}")


if __name__ == "__main__":
    main()
