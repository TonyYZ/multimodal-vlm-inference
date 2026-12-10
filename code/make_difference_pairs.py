"""Open-ended side-by-side check: "What is the difference between the two clips?"

Gesture pairs: the scalar-implicature pairs from make_gesture_magnitude_clips.py (final gesture partway vs all the way).
Animation pairs: the scalar-implicature animations differ only in their final animation (e.g. one flash vs many);
each video is cut to that final animation (after the last text slide, before the closing black) and the target and
control versions are put side by side in both left/right orders, with a silent soundtrack so the omni runners accept them.
Each row's answer is the true difference, for judge_differences.py. Writes processed/pair_difference/manifest.csv,
which test_gesture_omni.py --task difference reads.
"""
import csv
import subprocess
from pathlib import Path

import numpy as np

from extract_gold_descriptions import extract_gold

ROOT = Path(__file__).resolve().parents[1]
GESTURE_MANIFEST = ROOT / "processed" / "gesture_magnitude" / "manifest.csv"
ANIMATIONS = ROOT / "materials" / "animations"
ANIMATION_STORIES = ROOT / "materials" / "stories" / "TSC_EXP_2_Stories.rtf"
OUT = ROOT / "processed" / "pair_difference"
QUESTION = ("This video shows two clips side by side, one on the left and one on the right. "
            "What is the difference between the two clips? Answer in one or two sentences.")
ACTIONS = {"ScalarImplicature1": "turn a wheel", "ScalarImplicature2": "lift a bar",
           "ScalarImplicature3": "pull a bar", "ScalarImplicature4": "pull a bar"}


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def final_animation(video, fps=10):
    """Start and end (s) of the last animation slide: after the last white text slide, before the closing black."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"fps={fps},scale=160:90,format=gray",
                          "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    brightness = np.frombuffer(raw, np.uint8).reshape(-1, 90, 160).mean(axis=(1, 2))
    end = len(brightness)
    while brightness[end - 1] < 215:  # closing black (and the fade into it)
        end -= 1
    start = end
    while brightness[start - 1] < 248:  # animation frames are darker than the near-white text slides
        start -= 1
    return start / fps, (end - 1) / fps  # stop a frame early: the last frame can already be black


def gesture_rows():
    with GESTURE_MANIFEST.open(encoding="utf-8") as f:
        pairs = [row for row in csv.DictReader(f) if row["trial"] == "pair"]
    rows = []
    for row in pairs:
        action = ACTIONS[row["item"].split("(")[0]]
        full, part = ("left", "right") if row["answer"] == "left" else ("right", "left")
        rows.append(dict(video=row["video"], trial="gesture", question=QUESTION, item=row["item"],
                         answer=f"In the {full} clip the hands {action} all the way (completely); "
                                f"in the {part} clip they {action} only partway."))
    return rows


def animation_rows():
    stories = {r["task_name"]: r for r in extract_gold(ANIMATION_STORIES) if r["task_name"].startswith("Scalar")}
    (OUT / "animation_clips").mkdir(parents=True, exist_ok=True)
    clips = {}
    for name in stories:
        clip = OUT / "animation_clips" / f"{name}.mp4"
        start, end = final_animation(ANIMATIONS / f"{name}.m4v")
        ffmpeg("-ss", f"{start:.2f}", "-to", f"{end:.2f}", "-i", str(ANIMATIONS / f"{name}.m4v"), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip))
        clips[name] = clip
        print(f"{name:45s} final animation {start:.1f}-{end:.1f}s: {stories[name]['animation_descriptions'][-1]}")
    rows = []
    for name in sorted(stories):
        if "TargetPremise" not in name:
            continue
        other = name.replace("TargetPremise", "ControlPremise")
        for left, right in ((name, other), (other, name)):
            pair = OUT / "animation_pairs" / f"{left}__{right}.mp4"
            pair.parent.mkdir(parents=True, exist_ok=True)
            ffmpeg("-i", str(clips[left]), "-i", str(clips[right]), "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
                   "-filter_complex", "[0:v]pad=iw+40:ih:0:0:white,tpad=stop_mode=clone:stop_duration=2[l];"
                   "[1:v]tpad=stop_mode=clone:stop_duration=2[r];[l][r]hstack=inputs=2:shortest=1[v]",
                   "-map", "[v]", "-map", "2:a", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                   str(pair))
            describe = lambda n: stories[n]["animation_descriptions"][-1].removesuffix(", framed")
            rows.append(dict(video=pair.relative_to(ROOT).as_posix(), trial="animation", question=QUESTION,
                             item=name.split("_")[0],
                             answer=f"The left clip shows {describe(left)}; the right clip shows {describe(right)}."))
    return rows


def main():
    rows = gesture_rows() + animation_rows()
    with (OUT / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} pairs to {OUT / 'manifest.csv'}")


if __name__ == "__main__":
    main()
