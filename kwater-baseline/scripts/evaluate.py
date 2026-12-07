"""Evaluate competition-format JSONL on the fixed development partition."""
import argparse
import csv
import json
import stat
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jsonschema import Draft202012Validator
from label_schema import CODE_MAP
from main import osh
from risk_schema import risk_level
from scripts.common import dump, load_rows, parse_prediction
from scripts.dev_data import SOURCE, image_id, partitions
from scripts.prepare_dataset import TO_MODEL, convert
from scripts.rag import LawRetriever

SCHEMA = ROOT.parent / "kwater-local-kit/kit/prediction.schema.json"


def ratio(a, b):
    return a / b if b else None


def read_submission(path, wanted, validator):
    lines = defaultdict(list)
    issues = []
    total = parsed = 0
    fatal = []
    if path.name != "submission.jsonl" or not path.is_file():
        fatal.append("missing submission.jsonl")
        raw = b""
    else:
        if set(path.parent.iterdir()) != {path}:
            fatal.append("extra output entries")
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            fatal.append("not an ordinary single-link file")
        raw = path.read_bytes()
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        fatal.append("invalid UTF-8")
    if raw.startswith(b"\xef\xbb\xbf"):
        fatal.append("BOM prohibited by written specification")
    for n, line in enumerate(raw.split(b"\n"), 1):
        line = line.rstrip(b"\r")
        if not line.strip():
            continue
        total += 1
        try:
            obj, error = parse_prediction(line.decode("utf-8"), allow_fences=False)
        except UnicodeDecodeError as exc:
            obj, error = None, str(exc)
        if error:
            issues.append([n, error])
            continue
        parsed += 1
        key = obj.get("image_id") if isinstance(obj, dict) else None
        if not isinstance(key, str) or key not in wanted:
            issues.append([n, "unknown or absent image_id"])
            continue
        err = next(validator.iter_errors(obj), None)
        reason = "oversize line" if len(line) > 2**20 else err.message if err else None
        if not reason:
            for h in obj["hazards"].values():
                level = h["risk_level"]
                expected = risk_level(int(level["likelihood"]["score"]), int(level["severity"]["score"]))["risk"]
                if level["risk"] != {"grade": expected["label"], "score": expected["score"]}:
                    reason = "risk product or band mismatch"
                    break
        if reason:
            issues.append([n, reason])
        lines[key].append(None if reason else obj)
    valid = {k: values[0] for k, values in lines.items() if len(values) == 1 and values[0]}
    if not valid:
        fatal.append("no valid rows")
    return valid, dict(json_valid_rate=ratio(parsed, total), json_lines=total, parsed_lines=parsed,
                       submission_valid_rate=ratio(len(valid), len(wanted)), valid_images=len(valid),
                       missing_ids=sorted(wanted - lines.keys()),
                       duplicate_ids=sorted(k for k in lines if len(lines[k]) > 1),
                       line_errors=issues, run_errors=fatal)


def metrics(gold, pred):
    counts = defaultdict(Counter)
    errors = defaultdict(list)
    exact = matches = 0
    for key, row in gold.items():
        truth = row["hazards"]
        guess = pred.get(key, {}).get("hazards", {})
        exact += key in pred and truth.keys() == guess.keys()
        for c in truth.keys() | guess.keys():
            field = "fp" if c not in truth else "fn" if c not in guess else "tp"
            counts[c][field] += 1
            if field == "tp":
                matches += 1
                for dim in ("likelihood", "severity", "risk"):
                    errors[dim].append(abs(truth[c]["risk_level"][dim]["score"] -
                                           guess[c]["risk_level"][dim]["score"]))
    classes = []
    for code in CODE_MAP.values():
        tp, fp, fn = (counts[code][k] for k in ("tp", "fp", "fn"))
        classes.append(dict(code=code, tp=tp, fp=fp, fn=fn, support=tp+fn,
                            precision=ratio(tp, tp+fp) or 0, recall=ratio(tp, tp+fn) or 0,
                            f1=ratio(2*tp, 2*tp+fp+fn), included=bool(tp+fp+fn)))
    active = [r for r in classes if r["included"]]
    macro = ratio(sum(r["f1"] for r in active), len(active))
    miss = sum(r["fp"]+r["fn"] for r in classes)
    risk = {d: dict(mae=ratio(sum(errors[d]), matches), exact_rate=ratio(errors[d].count(0), matches))
            for d in ("likelihood", "severity", "risk")}
    return dict(official_macro_f1=macro, quantitative_points=None if macro is None else 70*macro,
                micro_f1=ratio(2*matches, 2*matches+miss), exact_match=ratio(exact, len(gold)),
                active_codes=len(active), risk=risk, matched_items=matches,
                matched_gold_fraction=ratio(matches, sum(r["support"] for r in classes))), classes


def rag_hits(gold, predictions, retriever):
    hits1 = hits3 = count = matched = 0
    for key, row in gold.items():
        for code, h in row["hazards"].items():
            refs = {r["id"] for r in h.get("references", []) if r["kind"] == "law"}
            if not refs:
                continue
            count += 1
            query = predictions.get(key, {}).get("hazards", {}).get(code)
            if query is None:
                continue
            matched += 1
            # Both modes query only fields available in final submissions.
            ranked = retriever.select(dict(code=TO_MODEL[code], evidence=query["evidence"],
                                           prevention=query["prevention"]))
            articles = list(dict.fromkeys(osh(ref) for ref in ranked))
            hits1 += bool(refs.intersection(articles[:1]))
            hits3 += bool(refs.intersection(articles[:3]))
    return dict(cited_gold_items=count, matched_queries=matched, hits1=hits1, hits3=hits3,
                hit_at_1=ratio(hits1, count), hit_at_3=ratio(hits3, count))


def inference_stats(path, gold, valid):
    if path is None:
        return None
    rows = load_rows(path)
    ids = [r["image_id"] for r in rows]
    if set(ids) != gold.keys() or len(ids) != len(gold):
        raise ValueError("Incomplete or duplicate inference audit IDs")
    success = {r["image_id"] for r in rows if r["success"]}
    return dict(failure_rate=(len(rows)-len(success))/len(rows), failed=len(rows)-len(success),
                retried=sum(len(r["attempts"]) > 1 for r in rows),
                success_output_mismatches=sorted(success ^ valid.keys()))


def submitted_citations(gold, pred):
    hits1 = hits3 = total = 0
    for key, row in gold.items():
        for code, h in row["hazards"].items():
            expected = {r["id"] for r in h.get("references", []) if r["kind"] == "law"}
            if expected:
                total += 1
                item = pred.get(key, {}).get("hazards", {}).get(code, {})
                actual = [r["id"] for r in item.get("references", []) if r["kind"] == "law"]
                hits1 += bool(expected.intersection(actual[:1]))
                hits3 += bool(expected.intersection(actual[:3]))
    return dict(cited_gold_items=total, hit_at_1=ratio(hits1, total), hit_at_3=ratio(hits3, total))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--submission", type=Path)
    p.add_argument("--audit", type=Path)
    p.add_argument("--schema", type=Path, default=SCHEMA)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.audit and not args.submission:
        p.error("--audit requires --submission")
    if args.submission and args.out.resolve().is_relative_to(args.submission.resolve().parent):
        p.error("Write evaluation files outside the submission directory")
    train, dev = partitions(args.source)
    gold = {image_id(r): {**r["target"], "image_id": image_id(r)} for r in dev}
    validator = Draft202012Validator(json.loads(args.schema.read_text(encoding="utf-8")))
    for row in gold.values():
        validator.validate(row)
    retriever = LawRetriever(load_rows(ROOT / "assets/laws.jsonl"), [convert(r) for r in train])
    scores, classes = metrics(gold, {})
    report = dict(mode="gold_text_only", dev_images=len(dev), train_images=len(train),
                  official_llm_score=None, model_metrics=None, submission_quality=None, inference=None,
                  gold_text_rag=rag_hits(gold, gold, retriever), model_text_rag=None, submitted_citations=None)
    if args.submission:
        pred, quality = read_submission(args.submission, gold.keys(), validator)
        scores, classes = metrics(gold, pred)
        report.update(mode="submission", submission_quality=quality, inference=inference_stats(args.audit, gold, pred))
        if quality["run_errors"]:
            report.update(quantitative_awarded=0, eligible=False)
        else:
            report.update(model_metrics=scores, quantitative_awarded=scores["quantitative_points"],
                          eligible=True, model_text_rag=rag_hits(gold, pred, retriever),
                          submitted_citations=submitted_citations(gold, pred))
    if not report["model_metrics"]:
        classes = [{k: v if k in ("code", "support") else None for k, v in row.items()} for row in classes]
    args.out.mkdir(parents=True, exist_ok=True)
    dump(args.out / "evaluation.json", report)
    with (args.out / "classes.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(classes[0]))
        writer.writeheader()
        writer.writerows(classes)


if __name__ == "__main__":
    main()
