"""Prepare reproducible LoRA inputs and benchmark citation retrieval on held-out labels."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main import convert as submission_row, osh
from run import check_training
from scripts.common import dump, load_rows, write_jsonl
from scripts.prepare_dataset import convert
from scripts.rag import LawRetriever


def split(rows):
    groups = defaultdict(list)
    frequencies = Counter()
    for row in rows:
        codes = row["target"]["hazards"]
        frequencies.update(codes.keys())
        # Keep nearby numbered photos together as a provisional proxy for a case.
        stem = Path(row["image"]).stem
        proxy = str((int(stem) - 1) // 10) if stem.isdecimal() else row["sample_id"]
        group = ("case:" + str(row["case_id"])) if row.get("case_id") else ("proxy:" + proxy)
        groups[group].append(row)
    remaining = frequencies.copy()
    train, dev = [], []
    for group in sorted(groups, key=lambda name: sha256(name.encode()).digest()):
        batch = groups[group]
        counts = Counter(code for row in batch for code in row["target"]["hazards"])
        if len(dev) < round(len(rows) * 0.2) and all(remaining[c] > n for c, n in counts.items()):
            remaining.subtract(counts)
            dev.extend(batch)
        else:
            train.extend(batch)
    return train, dev


def benchmark(train, dev, laws):
    retriever = LawRetriever(laws, train)
    prior = defaultdict(Counter)
    for row in train:
        for h in row["target"]["hazards"]:
            prior[h["code"]].update(osh(ref) for ref in h["related_laws"])
    total = hits = prior_hits = 0
    for row in dev:
        for h in row["target"]["hazards"]:
            expected = {osh(ref) for ref in h["related_laws"]}
            if not expected:
                continue
            total += 1
            found = retriever.select(h, row["target"]["scene_note"])
            hits += int(bool(found) and osh(found[0]) in expected)
            common = prior[h["code"]].most_common(1)
            prior_hits += int(bool(common) and common[0][0] in expected)
    return dict(cited_items=total, retrieved_top1_hits=hits, code_prior_top1_hits=prior_hits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "kwater-train")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "development")
    args = parser.parse_args()
    original = load_rows(args.source / "train.jsonl")
    partitions = split(original)
    args.out.mkdir(parents=True, exist_ok=True)
    datasets = []
    report = {}
    for name, partition in zip(("train", "dev"), partitions):
        dataset = [convert(row) for row in partition]
        items = check_training(dataset, args.source)
        for raw, model in zip(partition, dataset):
            expected = raw["target"]
            actual = submission_row(raw["sample_id"], model["target"])
            if actual != expected:
                raise ValueError(f"Submission conversion differs for {raw['sample_id']}")
        write_jsonl(args.out / f"{name}.jsonl", dataset)
        datasets.append(dataset)
        report[name] = dict(images=len(dataset), hazards=items,
                            code_counts=Counter(c for r in partition for c in r["target"]["hazards"]))
    report["law_retrieval_gold_text"] = benchmark(*datasets, load_rows(ROOT / "assets" / "laws.jsonl"))
    dump(args.out / "metrics.json", report)
    print(report)


if __name__ == "__main__":
    main()
