"""Convert the participant training archive (kwater-train.zip) to the folder layout and label schema run.py uses.

python scripts/prepare_dataset.py --train-zip kwater-train.zip --out data
  -> data/train/train.jsonl, data/train/images/, data/laws.jsonl (copied from assets/laws.jsonl)
Then: python run.py train --dataset-dir data --epochs 3
"""
import argparse
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risk_schema import risk_level  # noqa: E402

LAW_NAME = "산업안전보건기준에 관한 규칙"
from label_schema import CODE_MAP

TO_MODEL = {public: internal for internal, public in CODE_MAP.items()}


def law(ref):
    match = re.fullmatch(r"OSH-(\d+)(?:-(\d+))?", ref.get("id", "")) if ref.get("kind") == "law" else None
    if not match:
        return None
    article = f"{match[1]}-{match[2]}" if match[2] else int(match[1])
    return {"law_name": LAW_NAME, "article": article}


def convert(row):
    """One participant row -> one run.py row, or None when it cannot be expressed in the training schema."""
    t = row["target"]
    notes = row.get("notes") or {}
    hazards = []
    for code, h in (t.get("hazards") or {}).items():
        if code not in TO_MODEL:
            raise ValueError(f"Unknown hazard code {code!r} in {row['sample_id']}")
        lv, sv = h["risk_level"]["likelihood"]["score"], h["risk_level"]["severity"]["score"]
        laws = [x for x in (law(r) for r in h.get("references", [])) if x]
        hazards.append({"code": TO_MODEL[code], "evidence": h["evidence"], "prevention": h["prevention"],
                        "related_laws": laws, "risk_level": risk_level(lv, sv)})
    if t["status"] not in ("hazard", "no_visible_hazard") or (t["status"] == "hazard" and not hazards):
        return None
    note = t.get("scene_evidence") or notes.get("scene_note") or (hazards[0]["evidence"] if hazards else "")
    return {"sample_id": row["sample_id"], "image": row["image"],
            "target": {"schema_version": "4.1", "sample_id": row["sample_id"], "scene_state": t["status"],
                       "hazards": hazards, "scene_note": note}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-zip", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--laws", type=Path, default=ROOT / "assets" / "laws.jsonl")
    a = ap.parse_args()
    out = a.out / "train"
    (out / "images").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.train_zip) as z:
        names = [n for n in z.namelist() if not n.startswith("__MACOSX/")]
        label = next(n for n in names if PurePosixPath(n).name == "train.jsonl")
        prefix = label[: -len("train.jsonl")]
        rows = [json.loads(s) for s in z.read(label).decode("utf-8").splitlines() if s.strip()]
        kept, skipped = [], 0
        for row in rows:
            item = convert(row)
            if item is None:
                skipped += 1
                continue
            image = PurePosixPath(row["image"])
            if image.is_absolute() or ".." in image.parts:
                raise ValueError(f"{row['sample_id']}: unsafe image path {row['image']}")
            target = out / image
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(prefix + row["image"]) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            kept.append(item)
    with open(out / "train.jsonl", "w", encoding="utf-8") as f:
        for item in kept:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    shutil.copyfile(a.laws, a.out / "laws.jsonl")
    print(f"{len(kept)} training rows written to {out} ({skipped} skipped)")


if __name__ == "__main__":
    main()
