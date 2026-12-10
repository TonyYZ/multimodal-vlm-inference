"""Gesture magnitude sanity check (Yair's suggestion): can the models tell a partial gesture from a full one?

The scalar-implicature gesture videos come in pairs that differ only in the final, silent gesture
(e.g. TURN-WHEEL vs TURN-WHEEL-COMPLETELY). Each video is cut to that final gesture (the last silent
stretch of the soundtrack), labelled partial/complete from the story's last sentence, and every pair
is also put side by side (both left/right orders). Writes processed/gesture_magnitude/manifest.csv,
which test_gesture_omni.py --task magnitude reads.
"""
import csv
import re
import subprocess
from pathlib import Path

from extract_gold_descriptions import extract_gold

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = ROOT / "materials" / "gestures" / "OSF Stimuli Anonymized"
STORIES = ROOT / "materials" / "stories" / "TSC_EXP_1_Stories.rtf"
OUT = ROOT / "processed" / "gesture_magnitude"
SINGLE_QUESTION = ("This clip shows a silent hand gesture. Does the hand movement go only partway, or all the way? "
                   "Answer with exactly one of: partway, all the way.")
PAIR_QUESTION = ("This video shows two clips side by side, one on the left and one on the right. Each shows a "
                 "silent hand gesture. In which clip does the hand movement go further? "
                 "Answer with exactly one word: left or right.")


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def last_silence_start(video):
    log = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(video), "-af", "silencedetect=noise=-35dB:d=0.4",
                          "-f", "null", "-"], capture_output=True, text=True).stderr
    starts = [float(s) for s in re.findall(r"silence_start: ([\d.]+)", log)]
    ends = [float(e) for e in re.findall(r"silence_end: ([\d.]+)", log)]
    start = starts[-1]
    # Merge silences split by a short blip (< 0.3 s) so the cut starts at the end of the speech.
    for previous_start, previous_end in reversed(list(zip(starts[:-1], ends))):
        if start - previous_end > 0.3:
            break
        start = previous_start
    return start


def main():
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    (OUT / "pairs").mkdir(parents=True, exist_ok=True)
    stories = {row["task_name"]: row for row in extract_gold(STORIES) if row["task_name"].startswith("ScalarImplicature")}
    rows, clips = [], {}
    for name, story in sorted(stories.items()):
        magnitude = "complete" if "COMPLETELY" in story["text_segments"][-1] else "partial"
        clip = OUT / "clips" / f"{name}_{magnitude}.mp4"
        ffmpeg("-ss", f"{max(last_silence_start(VIDEOS / f'{name}.mp4') - 0.25, 0):.2f}", "-i", str(VIDEOS / f"{name}.mp4"),
               "-c:v", "libx264", "-c:a", "aac", str(clip))
        clips[name] = (clip, magnitude)
        rows.append(dict(video=clip.relative_to(ROOT).as_posix(), trial="single", question=SINGLE_QUESTION,
                         answer="partway" if magnitude == "partial" else "all the way", item=name))
    for name, (clip, magnitude) in sorted(clips.items()):
        other = name.replace("TargetPremise", "ControlPremise")
        if other == name:
            continue
        other_clip, other_magnitude = clips[other]
        assert magnitude != other_magnitude, name
        for left, right in ((clip, other_clip), (other_clip, clip)):
            pair = OUT / "pairs" / f"{left.stem}__{right.stem}.mp4"
            # A white gap separates the clips; the (silent) soundtracks are mixed so neither side is favoured.
            ffmpeg("-i", str(left), "-i", str(right), "-filter_complex",
                   "[0:v]pad=iw+40:ih:0:0:white,tpad=stop_mode=clone:stop_duration=2[l];"
                   "[1:v]tpad=stop_mode=clone:stop_duration=2[r];[l][r]hstack=inputs=2:shortest=1[v];"
                   "[0:a][1:a]amix=inputs=2:duration=longest[a]",
                   "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-c:a", "aac", str(pair))
            further = "left" if left.stem.endswith("complete") else "right"
            rows.append(dict(video=pair.relative_to(ROOT).as_posix(), trial="pair", question=PAIR_QUESTION,
                             answer=further, item=name.replace("_TargetPremise", "")))
    with (OUT / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} trials to {OUT / 'manifest.csv'}")


if __name__ == "__main__":
    main()
