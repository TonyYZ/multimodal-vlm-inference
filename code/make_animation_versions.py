"""Paraphrase and blank versions of the animation videos (the animation counterpart of make_gesture_versions.py).

Every animation slide is replaced, for its whole duration, by
  paraphrase - a text slide with what the animation means in the story (PARAPHRASE, e.g. "punch the bag many
               times"), completing the text slide before it as the words of the gesture speech_text version do;
               black on white, centred, in the original slides' font at the height of the story's previous text slide
  blank      - a blank (white) slide
In the Supplement stories the animation (a spot) appears on top of a text slide instead of on its own slide; there
the slide is frozen as it was just before the spot (blank) and the paraphrase is written under its text
(paraphrase), as in the gesture versions.
The other slides and all timing are unchanged. A slide runs from the first frame after the previous text slide
until the last frame before the next text slide (or the end of the video), found frame by frame around the text
and animation spans of processed/split_animations/<video>/manifest.json.
Writes processed/animation_versions/{paraphrase,blank}/<video>.mp4, index.jsonl (the vlm_sequences index with the
pure-video path swapped, for feed_experiment.py --sequence-index) and slots.csv.
"""
import csv
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "processed" / "split_animations"
GOLD = ROOT / "processed" / "animation_gold_descriptions.json"
INDEX = ROOT / "processed" / "vlm_sequences" / "index.jsonl"
OUT = ROOT / "processed" / "animation_versions"
FONT = Path.home() / "AppData/Local/Microsoft/Windows/Fonts/american-typewriter.ttf"  # as on the original slides
WRAP = 880  # widest text line on the original slides (px, 960-wide frame)
SMALL = (160, 120)  # analysis frame size
# (story, stage direction in animation_gold_descriptions.json) -> what the animation means, completing the text slide before it.
PARAPHRASE = {
    ("Homogeneity1", "3 rows of 3 grey stars each appear on left & disappear, 3 rows of 3 grey triangles each appear on right & disappear"):
        "a group of stars on the left and a group of triangles on the right",
    ("Homogeneity1", "blue spot appears on left (centered on where the group of stars was) & disappears"): "laser the stars",
    ("Homogeneity2", "3 columns of 3 colorless diamonds each appear on top & disappear, 3 columns of 3 colorless squares appear on bottom & disappear"):
        "a group of diamonds at the top and a group of squares at the bottom",
    ("Homogeneity2", "blue spot appears on top (centered on where the group of diamonds was) & disappears"): "color in the diamonds",
    ("Presupposition1", "bar is green at first, then slowly whole bar is blue"): "turn blue",
    ("Presupposition2", "green bar is unspotted at first, then slowly whole bar is spotted"): "become spotted",
    ("ScalarImplicature1", "multiple flashes roughly in the center of the screen, framed"): "punch the bag many times",
    ("ScalarImplicature1", "1 flash in the center of the screen, framed"): "punch the bag once",
    ("ScalarImplicature2", "16 flashes in a horizontal row, framed"): "hit a whole row of targets",
    ("ScalarImplicature2", "1 flash in the center of the screen, framed"): "hit one target",
    ("ScalarImplicature3", "19 distinct swirls, clustered around the center of the screen, framed"): "paint many swirls",
    ("ScalarImplicature3", "1 swirl in the center of the screen, framed"): "paint one swirl",
    ("Supplement1", 'pink spot appears under "this" & disappears'): "with a pink laser",
    ("Supplement1", "pink spot appears in the center of the screen & disappears"): "which will involve a pink laser",
    ("Supplement2", 'purple spot appears under "this" & disappears'): "in purple",
    ("Supplement2", "purple spot appears in the center of the screen & disappears"): "which will be purple",
}
CHANGED = 8  # a frame differs from another if more than this many analysis pixels differ by > 5 grey levels


def frames(video):
    """All frames, small and grey, plus the frame rate."""
    rate = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                    "stream=r_frame_rate", "-of", "csv=p=0", str(video)], text=True).strip()
    fps = eval(rate)
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"scale={SMALL[0]}:{SMALL[1]}",
                                   "-f", "rawvideo", "-pix_fmt", "gray", "-"])
    return np.frombuffer(raw, np.uint8).reshape(-1, SMALL[1], SMALL[0]).astype(float), fps


def text_times(manifest):
    """A time safely inside each text slide: the middle of its text span after trimming any overlap with an
    animation span (the automatic split sometimes runs a text span into the animation next to it)."""
    times = []
    for text in manifest["text_spans"]:
        start, end = text["start"], text["end"]
        for anim in manifest["animation_spans"]:
            if anim["start"] <= start < anim["end"]:
                start = anim["end"]
            if anim["start"] < end <= anim["end"]:
                end = anim["start"]
        if end > start:
            times.append((start + end) / 2)
    return times


def slots(manifest, grey, fps):
    """(first, last + 1, overlay) of each animation slide: from the first frame that differs from the text slide
    before it to the last frame that differs from the text slide after it (or the end of the video); for an
    overlay, until the frame before the animation comes back."""
    times, n = text_times(manifest), len(grey)
    same = lambda f, ref: (np.abs(grey[f] - grey[ref]) > 5).sum() <= CHANGED
    result = []
    for span in manifest["animation_spans"]:
        middle = (span["start"] + span["end"]) / 2
        before = [t for t in times if t < middle]
        after = [t for t in times if t > middle]
        first, start_ref = 0, None
        if before:
            start_ref = int(round(max(before) * fps))
            first = next(f for f in range(start_ref, n) if not same(f, start_ref))
        last = n
        if after:
            ref = int(round(min(after) * fps))
            last = next(f for f in range(ref, -1, -1) if not same(f, ref)) + 1
        # Overlay (Supplement): the frame before the animation comes back once the spot is gone.
        back = next((f for f in range(first + 1, last) if same(f, start_ref)), None) if first else None
        result.append((first, back or last, start_ref if back is not None else None))
    return result


def text_height(image):
    """Height (px) of the tallest text line on a text slide: longest run of rows with dark pixels."""
    dark = (np.asarray(image.convert("L")) < 128).any(axis=1)
    best = run = 0
    for row in dark:
        run = run + 1 if row else 0
        best = max(best, run)
    return best


def text_slide(words, base, height, colour, path, centre=.5):
    """words, centred on a plain slide (base = slide size) or, for an overlay, under the text of a frozen frame."""
    image = Image.new("RGB", base, colour) if isinstance(base, tuple) else base.copy()
    draw = ImageDraw.Draw(image)
    points = 10
    while points < 200:  # font size whose "Ag" line matches the story's text height
        font = ImageFont.truetype(FONT, points + 1)
        box = draw.textbbox((0, 0), "Ag", font=font)
        if box[3] - box[1] > height:
            break
        points += 1
    font = ImageFont.truetype(FONT, points)
    lines, line = [], ""
    for word in words.split():
        trial = f"{line} {word}".strip()
        if line and draw.textlength(trial, font=font) > WRAP:
            lines.append(line)
            line = word
        else:
            line = trial
    lines.append(line)
    text = "\n".join(lines)
    spacing = int(points * .35)
    box = draw.multiline_textbbox((0, 0), text, font=font, spacing=spacing, align="center")
    x = (image.width - (box[2] - box[0])) / 2 - box[0]
    y = image.height * centre - (box[3] - box[1]) / 2 - box[1]
    draw.multiline_text((x, y), text, font=font, fill=(0, 0, 0), spacing=spacing, align="center")
    image.save(path)


def frame_at(video, index, fps, path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{index / fps:.4f}", "-i", str(video), "-frames:v", "1",
                    str(path)], check=True)
    return Image.open(path).convert("RGB")


def main():
    versions = ["paraphrase", "blank"]
    gold = {entry["task_name"]: entry["animation_descriptions"] for entry in json.load(GOLD.open(encoding="utf-8"))}
    index = [json.loads(line) for line in INDEX.open(encoding="utf-8")]
    rows = []
    for version in versions:
        (OUT / version).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for entry in index:
            source = ROOT / entry["source_video"].replace("\\", "/")
            name = source.stem
            manifest = json.load((SPLIT / name / "manifest.json").open(encoding="utf-8"))
            grey, fps = frames(source)
            found = slots(manifest, grey, fps)
            descriptions = gold[name]
            assert len(found) == len(descriptions), name
            first_text = Image.open(ROOT / manifest["text_spans"][0]["representative_frame"].replace("\\", "/"))
            size = first_text.size
            colour = first_text.convert("RGB").getpixel((5, 5))
            for version in versions:
                inputs, chain, last = [], [], "[0:v]"
                for i, ((first, end, overlay), words) in enumerate(zip(found, descriptions)):
                    slide = Path(tmp) / f"{name}_{version}_{i}.png"
                    frozen = frame_at(source, overlay, fps, Path(tmp) / "frozen.png") if overlay is not None else size
                    height = text_height(frozen if overlay is not None else Image.open(ROOT / (
                        [t for t in manifest["text_spans"] if t["end"] <= first / fps + .5] or manifest["text_spans"][:1]
                    )[-1]["representative_frame"].replace("\\", "/")))
                    if version == "paraphrase":
                        words = PARAPHRASE[name.split("_")[0], words]
                        text_slide(words, frozen, height, colour, slide, centre=.72 if overlay is not None else .5)
                    elif overlay is not None:
                        frozen.save(slide)
                    else:
                        Image.new("RGB", size, colour).save(slide)
                    inputs += ["-i", str(slide)]
                    label = f"[v{i}]"
                    chain.append(f"{last}[{i + 1}:v]overlay=0:0:enable='between(n,{first},{end - 1})'{label}")
                    last = label
                    if version == "paraphrase":
                        rows.append(dict(video=name, slot=i, paraphrase=words, start=round(first / fps, 3),
                                         end=round(end / fps, 3), overlay=overlay is not None))
                out = OUT / version / f"{name}.mp4"
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source), *inputs, "-filter_complex",
                                ";".join(chain), "-map", last, "-map", "0:a?", "-c:v", "libx264", "-crf", "18",
                                "-pix_fmt", "yuv420p", "-c:a", "copy", str(out)], check=True)
            print(name, [(round(a / fps, 2), round(b / fps, 2), "overlay" if o is not None else "") for a, b, o in found])
    for version in versions:
        with (OUT / version / "index.jsonl").open("w", encoding="utf-8") as f:
            for entry in index:
                video = f"processed/animation_versions/{version}/{Path(entry['source_video'].replace(chr(92), '/')).stem}.mp4"
                entry = dict(entry, qwen_content_pure_video=[dict(item, video=video) if item["type"] == "video" else item
                                                             for item in entry["qwen_content_pure_video"]])
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    with (OUT / "slots.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["video", "slot", "paraphrase", "start", "end", "overlay"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
