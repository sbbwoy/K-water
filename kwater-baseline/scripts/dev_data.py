"""Stable public-format IDs and a cross-partition audit for the development split."""
import argparse
import hashlib
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.common import dump, load_rows, write_jsonl
from scripts.develop import split
from label_schema import CODE_MAP

SOURCE = ROOT.parent / "kwater-train"


def image_id(row):
    return hashlib.sha256(row["sample_id"].encode()).hexdigest()[:32]


def partitions(source=SOURCE):
    rows = load_rows(source / "train.jsonl")
    if len({image_id(r) for r in rows}) != len(rows):
        raise ValueError("Duplicate sample_id or development image_id")
    return split(rows)


def audit(source, out):
    import numpy as np
    from PIL import Image, ImageOps
    train, dev = partitions(source)
    n = 32
    basis = np.cos(np.pi / n * (np.arange(n) + 0.5) * np.arange(8)[:, None])
    basis[0] /= np.sqrt(2)
    records = []
    for name, rows in (("train", train), ("dev", dev)):
        for row in rows:
            path = source / row["image"]
            with Image.open(path) as im:
                gray = ImageOps.exif_transpose(im).convert("L").resize((n, n), Image.Resampling.LANCZOS)
                freq = (basis @ np.asarray(gray) @ basis.T).ravel()[1:]
            median = np.median(freq)
            bits = sum(int(v > median) << i for i, v in enumerate(freq))
            records.append(dict(split=name, sample_id=row["sample_id"], image_id=image_id(row),
                                image=row["image"], case_id=row.get("case_id"),
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), phash=f"{bits:016x}"))
    a, b = records[:len(train)], records[len(train):]
    pairs = []
    for left in a:
        for right in b:
            distance = (int(left["phash"], 16) ^ int(right["phash"], 16)).bit_count()
            if distance <= 6 or left["sha256"] == right["sha256"]:
                pairs.append(dict(train=left["sample_id"], dev=right["sample_id"], distance=distance,
                                  identical=left["sha256"] == right["sha256"]))
    counts = [Counter(c for r in part for c in r["target"]["hazards"]) for part in (train, dev)]
    report = dict(train=len(train), dev=len(dev), duplicate_ids=0,
                  exact_cross_pairs=sum(p["identical"] for p in pairs), perceptual_threshold=6,
                  candidate_pairs=len(pairs), case_ids_available=sum(bool(r["case_id"]) for r in records),
                  shared_case_ids=sorted({r["case_id"] for r in a if r["case_id"]} &
                                         {r["case_id"] for r in b if r["case_id"]}),
                  classes={c: dict(train=counts[0][c], dev=counts[1][c]) for c in CODE_MAP.values()})
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "split-hashes.jsonl", records)
    dump(out / "candidate-pairs.json", pairs)
    dump(out / "quality.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--out", type=Path, default=ROOT.parent / "evaluation-private")
    args = p.parse_args()
    print(audit(args.source, args.out))
