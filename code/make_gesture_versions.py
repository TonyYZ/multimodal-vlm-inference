"""Speech-only and blank versions of the gesture videos (Yair's ceiling / floor check).

Every gesture in a story is located automatically: a gesture is a silent stretch of the soundtrack (the speaker
stops talking while gesturing) that contains a burst of motion. The slot runs from the motion onset (the hands
often start rising during the last spoken word) to the end of the motion or the next speech, whichever is first.
  blank        - during each slot the video stays on the frame right before the gesture started (audio unchanged);
                 a gesture that directly follows another (e.g. crosses then coins) keeps the earlier resting frame
  speech_text  - the same frozen frame, with the gesture's words written on screen (e.g. "turn the wheel")
The gestures are read from the story text (TSC_EXP_1_Stories.rtf) in order; GESTURE_WORDS gives their words.
Writes processed/gesture_versions/{blank,speech_text}/<video>.mp4 and slots.csv (one row per gesture slot).
Run with --check to only print the detected slots next to the story's gestures, --only <prefix> to re-render a subset.
"""
import argparse
import csv
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from extract_gold_descriptions import rtf_to_text

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = ROOT / "materials" / "gestures" / "OSF Stimuli Anonymized"
STORIES = ROOT / "materials" / "stories" / "TSC_EXP_1_Stories.rtf"
OUT = ROOT / "processed" / "gesture_versions"
FONT = "C:/Windows/Fonts/arialbd.ttf"
STEP = 0.04  # analysis frame (s)
GESTURE = re.compile(r"\[[A-Z]+-rep3\][\w-]*|this_[A-Z-]+|\b[A-Z]{2,}(?:-\w+)*\b")

# Words for each gesture, following the clear-true controls (paraphrases of the gestural premise). These are the
# words shown on screen in the paraphrase videos. IX-left (Homogeneity2) points to the crosses: "the crosses", as in the
# story file and design file (the "New controls" file said "coins" until corrected).
GESTURE_WORDS = {
    "[CROSS-rep3]_left": "crosses", "[COIN-rep3]_right": "coins", "[COIN-rep3]_center-right": "coins",
    "[CROSS-rep3]_left_HIGH": "crosses high up", "[COIN-rep3]_right_LOW": "coins low down",
    "[CROSS-rep3]_left_defaultheight": "crosses", "[COIN-rep3]_right_defaultheight": "coins",
    "TAKE-2-handed-right": "take the coins", "TAKE-1-handed-neutral_locus": "take the coins",
    "IX-left": "the crosses", "IX-left-HIGH": "the crosses", "IX-left_defaultheight": "the crosses",
    "TURN-WHEEL": "turn the wheel", "TURN-WHEEL-COMPLETELY": "turn the wheel completely",
    "TURN-SMALL-WHEEL": "turn the small wheel", "TURN-SMALL-WHEEL-COMPLETELY": "turn the small wheel completely",
    "TURN-LARGE-WHEEL": "turn the large wheel",
    "LIFT": "lift the bar", "LIFT-COMPLETELY": "lift the bar completely",
    "PULL": "pull the bar", "PULL-COMPLETELY": "pull the bar completely",
    "WAKE-UP": "wake up", "REMOVE-GLASSES": "remove their glasses",
    "this_HIT": "by hitting her", "HIT": "which will involve hitting her",
    "this_SHOOT-BASKETBALL": "by shooting a basketball", "SHOOT-BASKETBALL": "which will involve shooting a basketball",
}

# What each gesture looks like in the original videos (checked frame by frame): the form only, not what it means, as
# the animation golds give only what is on screen. Directions are the speaker's own left / right. The "this_" gestures
# are made while saying "this" (co-speech); all others are silent.
GESTURE_GOLD = {
    "[CROSS-rep3]_left": "silent gesture: the two index fingers crossed over each other, three times, on the speaker's left",
    "[CROSS-rep3]_left_defaultheight": "silent gesture: the two index fingers crossed over each other, three times, on the speaker's left at chest height",
    "[CROSS-rep3]_left_HIGH": "silent gesture: the two index fingers crossed over each other, three times, on the speaker's left up at head height",
    "[COIN-rep3]_right": "silent gesture: one hand makes a small circle with thumb and index finger, three times, on the speaker's right",
    "[COIN-rep3]_right_defaultheight": "silent gesture: one hand makes a small circle with thumb and index finger, three times, on the speaker's right at chest height",
    "[COIN-rep3]_right_LOW": "silent gesture: one hand makes a small circle with thumb and index finger, three times, moving down low on the speaker's right",
    "[COIN-rep3]_center-right": "silent gesture: one hand makes a small circle with thumb and index finger, three times, just right of center",
    "TAKE-2-handed-right": "silent gesture: both hands reach out to the speaker's right, where she made the circles, close into fists and pull back to the chest",
    "TAKE-1-handed-neutral_locus": "silent gesture: one open hand reaches forward, closes into a fist and pulls back",
    "IX-left": "silent gesture: the index finger points to the speaker's left, where she crossed her fingers",
    "IX-left_defaultheight": "silent gesture: the index finger points to the speaker's left at chest height, where she crossed her fingers",
    "IX-left-HIGH": "silent gesture: the index finger points up to the speaker's left, where she crossed her fingers up high",
    "TURN-WHEEL": "silent gesture: both fists, in front of the chest, rotate together part of a turn",
    "TURN-WHEEL-COMPLETELY": "silent gesture: both fists, in front of the chest, rotate together a full turn, the arms crossing over",
    "TURN-SMALL-WHEEL": "silent gesture: both fists, close together in front of the chest, rotate together part of a turn",
    "TURN-SMALL-WHEEL-COMPLETELY": "silent gesture: both fists, close together in front of the chest, rotate together a full turn, the arms crossing over",
    "TURN-LARGE-WHEEL": "silent gesture: both fists, held far apart with the arms wide, rotate together part of a turn",
    "LIFT": "silent gesture: both fists rise from the shoulders to about head height, not all the way up",
    "LIFT-COMPLETELY": "silent gesture: both fists push all the way up above the head, arms straight",
    "PULL": "silent gesture: both arms reach forward with fists, then pull back part of the way",
    "PULL-COMPLETELY": "silent gesture: both arms reach forward with fists, then pull all the way back to the shoulders",
    "WAKE-UP": "silent movement, no hands: the head and upper body jerk up and back",
    "REMOVE-GLASSES": "silent gesture: both hands, fingers curled, at the temples beside the eyes, then move down and away from the face",
    "HIT": "silent gesture: one open hand is raised and swung down quickly",
    "this_HIT": "gesture made while saying 'this': one open hand is raised and swung down quickly",
    "SHOOT-BASKETBALL": "silent gesture: both hands, palms up, raised beside the head and pushed up and forward with a flick of the wrists",
    "this_SHOOT-BASKETBALL": "gesture made while saying 'this': both hands, palms up, raised beside the head and pushed up and forward with a flick of the wrists",
}

# Co-speech gestures have no silent slot; their slot is set by hand from the motion burst.
MANUAL_SLOTS = {"Supplement1_ControlPremise": [(8.04, 9.56)]}  # HIT made while saying "like this"


def story_gestures():
    gestures = {}
    for block in re.split(r"\n(?=[A-Z][a-zA-Z]+\d_\w+)", rtf_to_text(STORIES)):
        head, _, body = block.partition("\n")
        story = body.split("Target inference")[0].split("Matching inference")[0]
        gestures[head.strip()] = GESTURE.findall(story)
    return gestures


def motion_and_loudness(video):
    """Per 40 ms: mean absolute frame difference (160x90 grey) and peak loudness (dB)."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"fps={1 / STEP},scale=160:90,format=gray",
                          "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 90, 160).astype(float)
    motion = np.r_[0, np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))]
    motion = np.convolve(motion, np.ones(5) / 5, mode="same")
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    sound = np.frombuffer(raw, np.int16).astype(float) / 32768
    hop = int(16000 * STEP)
    n = min(len(motion), len(sound) // hop)
    loud = 20 * np.log10(np.abs(sound[:n * hop]).reshape(n, hop).max(axis=1) + 1e-9)
    return motion[:n], loud


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2]))


def detect_slots(video, silence_db=-40, min_silence=.2, blip=.2, min_motion=.5, active=.3, lead=1.0):
    motion, loud = motion_and_loudness(video)
    base = np.median(motion)
    silences = []
    for start, end in runs(loud < silence_db):  # merge silences split by a short noise blip (breath, click)
        if silences and (start - silences[-1][1]) * STEP < blip:
            silences[-1][1] = end
        else:
            silences.append([start, end])
    slots, previous = [], 0
    for k, (start, end) in enumerate(silences):
        limit = silences[k + 1][0] if k + 1 < len(silences) else len(motion)  # never run into the next pause
        if (end - start) * STEP < min_silence or (motion[start:end] - base).clip(0).sum() * STEP < min_motion:
            continue  # a pause without a gesture (or only a small fidget)
        onset = start
        while onset > previous and start - onset < lead / STEP and motion[onset - 1] > base + active:
            onset -= 1
        # End: the last moving frame in the silence (gestures can pause mid-way), then on while the hands are
        # still moving (retraction during the next words), for at most `lead` seconds.
        offset = start + int(np.flatnonzero(motion[start:end] > base + active).max()) + 1
        while offset < limit and offset - end < lead / STEP and motion[offset] > base + active:
            offset += 1
        slots.append((round(onset * STEP, 2), round(offset * STEP, 2)))
        previous = offset
    return slots


def frame_at(video, time, path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-ss", f"{max(time, 0):.3f}", "-frames:v", "1",
                    str(path)], check=True)


def caption(image_path, words, out_path):
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(FONT, 56)
    box = draw.textbbox((0, 0), words, font=font)
    width, height = box[2] - box[0], box[3] - box[1]
    x, y = (image.width - width) // 2, image.height - height - 70
    draw.rectangle((x - 24, y - 18, x + width + 24, y + height + 24), fill=(0, 0, 0))
    draw.text((x, y - box[1]), words, font=font, fill=(255, 255, 255))
    image.save(out_path)


def render(video, slots, stills, out_path):
    """Overlay each still image on the video during its slot; audio is copied unchanged."""
    inputs, chain, last = ["-i", str(video)], [], "0:v"
    for i, ((start, end), still) in enumerate(zip(slots, stills), start=1):
        inputs += ["-i", str(still)]
        chain.append(f"[{last}][{i}:v]overlay=enable='between(t,{start},{end})'[v{i}]")
        last = f"v{i}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", ";".join(chain), "-map", f"[{last}]",
                    "-map", "0:a", "-c:a", "copy", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                    str(out_path)], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="only print detected slots vs story gestures")
    parser.add_argument("--only", help="re-render only the videos whose name starts with this (slots.csv stays complete)")
    args = parser.parse_args()
    gestures = story_gestures()
    rows, problems = [], []
    for video in sorted(VIDEOS.glob("*.mp4")):
        slots, expected = MANUAL_SLOTS.get(video.stem) or detect_slots(video), gestures[video.stem]
        status = "ok" if len(slots) == len(expected) else "MISMATCH"
        print(f"{status:8s} {video.stem:45s} " + "  ".join(f"{g}@{a:.2f}-{b:.2f}" for g, (a, b) in zip(expected, slots))
              + (f"   found {slots} for {expected}" if status != "ok" else ""))
        if status != "ok":
            problems.append(video.stem)
            continue
        rows += [dict(video=video.name, slot=i, gesture=g, words=GESTURE_WORDS[g], start=a, end=b)
                 for i, (g, (a, b)) in enumerate(zip(expected, slots), start=1)]
        if args.check or (args.only and not video.stem.startswith(args.only)):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            frozen, captioned = [], []
            for i, (g, (start, end)) in enumerate(zip(expected, slots)):
                still = Path(tmp) / f"frozen{i}.png"
                if i and start - slots[i - 1][1] < .1:  # follows the previous gesture without a rest (CROSS, COIN):
                    still = frozen[-1]  # keep the previous resting frame rather than a raised hand
                else:
                    frame_at(video, start - STEP, still)
                captioned.append(Path(tmp) / f"caption{i}.png")
                caption(still, GESTURE_WORDS[g], captioned[-1])
                frozen.append(still)
            render(video, slots, frozen, OUT / "blank" / video.name)
            render(video, slots, captioned, OUT / "speech_text" / video.name)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "slots.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["video", "slot", "gesture", "words", "start", "end"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} slots in {len(set(r['video'] for r in rows))} videos; mismatches: {problems or 'none'}")


if __name__ == "__main__":
    main()
