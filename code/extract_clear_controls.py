"""Clear true / clear false control statements for both studies, written to JSON.

Animation: materials/stories/TSC_EXP_2_Stories - New controls.docx
    -> code/task_statements_clear_controls.json, keyed like code/task_statements.json
       ({"materials\\animations\\<story>.m4v": {"clear_true": ..., "clear_false": ...}}); read by feed_experiment.py.
Gesture:   materials/stories/TSC_EXP_1_Stories - New controls.rtf
    -> code/gesture_statements_clear_controls.json, keyed by video stem
       ({"<story>": {"clear_true": ..., "clear_false": ...}}); read by test_gesture_omni.py.
       Iconicity items have no clear controls; their matching / mismatching inferences are used instead.
Both use CLEAR_CONTROL from extract_gold_descriptions.py, so trailing bracketed notes
("[paraphrase of animated premise]") are dropped the same way, and the first letter is capitalized.
"""
import html
import json
import re
import zipfile
from pathlib import Path

from extract_gold_descriptions import CLEAR_CONTROL, extract_gold

ROOT = Path(__file__).resolve().parents[1]
ANIMATION_DOCX = ROOT / "materials" / "stories" / "TSC_EXP_2_Stories - New controls.docx"
GESTURE_RTF = ROOT / "materials" / "stories" / "TSC_EXP_1_Stories - New controls.rtf"
ANIMATION_OUT = ROOT / "code" / "task_statements_clear_controls.json"
GESTURE_OUT = ROOT / "code" / "gesture_statements_clear_controls.json"
HEADING = re.compile(r"^(?:Homogeneity|Presupposition|ScalarImplicature|Supplement)\d+_(?:Target|Control)Premise(?:\([^)]+\))?$")


def sentence(text):
    return text[0].upper() + text[1:]


def paragraphs(path):
    xml = zipfile.ZipFile(path).read("word/document.xml").decode("utf-8")
    for paragraph in re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S):
        yield html.unescape("".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", paragraph, flags=re.S))).strip()


def animation_controls():
    statements, story = {}, None
    for text in paragraphs(ANIMATION_DOCX):
        if HEADING.match(text):
            story = f"materials\\animations\\{text}.m4v"
            statements[story] = {}
        elif story and (match := CLEAR_CONTROL.match(text)):
            statements[story][f"clear_{match[1]}"] = sentence(match[2])
    return statements


def gesture_controls():
    return {row["task_name"]: {"clear_true": sentence(row["clear_true"]), "clear_false": sentence(row["clear_false"])}
            for row in extract_gold(GESTURE_RTF) if row["clear_true"] and row["clear_false"]}


def write(statements, path):
    incomplete = [s for s, entry in statements.items() if set(entry) != {"clear_true", "clear_false"}]
    if incomplete:
        raise ValueError(f"Stories without both controls: {incomplete}")
    path.write_text(json.dumps(statements, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(statements)} stories to {path}")


if __name__ == "__main__":
    write(animation_controls(), ANIMATION_OUT)
    write(gesture_controls(), GESTURE_OUT)
