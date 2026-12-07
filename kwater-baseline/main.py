"""Operational entry for the Qwen3-VL-4B LoRA baseline (model, prompt and law retrieval unchanged).

Thin wrapper: /input/manifest.jsonl -> the baseline's own infer + format_submission -> /output/submission.jsonl (one photo per line)
in the competition schema (status, hazards{code}, risk_level, references OSH-n).
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scripts.common import accepted, checked_attempt, load_model, load_rows, seed_all  # noqa: E402
from submission import format_submission  # noqa: E402

from label_schema import CODE_MAP
LIKELIHOOD = ("최하", "하", "중", "상", "최상")
SEVERITY = ("소", "중", "대", "최대")
BANDS = ((3, "매우낮음"), (6, "낮음"), (8, "보통"), (12, "약간높음"), (15, "높음"), (20, "매우높음"))


def clip(text, limit):
    return "".join(list(re.sub(r"\s+", " ", str(text or "")).strip())[:limit])


def osh(law):
    match = re.fullmatch(r"(?:제)?(\d+)(?:조)?(?:(?:의|-)(\d+))?", str(law.get("article", "")).strip())
    if not match:
        return None
    return f"OSH-{int(match.group(1))}" + (f"-{int(match.group(2))}" if match.group(2) else "")


def convert(image_id, pred):
    if not pred or pred.get("scene_state") not in ("hazard", "no_visible_hazard"):
        raise ValueError("Missing or invalid prediction")
    record = {"schema_version": "1.0", "image_id": image_id, "hazards": {}}
    for h in (pred or {}).get("hazards", []):
        code = CODE_MAP.get(h.get("code"))
        if not code or code in record["hazards"] or len(record["hazards"]) >= 3:
            continue
        lv, sv = h["risk_level"]["likelihood"]["score"], h["risk_level"]["severity"]["score"]
        score = lv * sv
        item = {"evidence": clip(h["evidence"], 240) or "사진 근거", "prevention": clip(h["prevention"], 480) or "예방수칙",
                "risk_level": {"likelihood": {"grade": LIKELIHOOD[lv - 1], "score": lv},
                               "severity": {"grade": SEVERITY[sv - 1], "score": sv},
                               "risk": {"grade": next(g for top, g in BANDS if score <= top), "score": score}}}
        refs = [r for r in (osh(law) for law in h.get("related_laws", [])) if r][:3]
        item["references"] = [{"kind": "law", "id": r} for r in dict.fromkeys(refs)]
        record["hazards"][code] = item
    if record["hazards"]:
        record["status"] = "hazard"
    else:
        record["status"] = "no_visible_hazard"   # the competition accepts hazard or no_visible_hazard only
        record["scene_evidence"] = clip((pred or {}).get("scene_note"), 240) or "사진에서 확인되는 위험이 없습니다."
    return record


BATCH = int(os.environ.get("KW_BATCH", "16"))
USER_TEXT = "이 현장사진을 평가하고 지정된 JSON 하나만 출력한다."   # same as scripts/common.encode_sample


def infer_batched(rows, image_root, audit_path, adapter):
    """Batch greedy decoding, then retry failed images individually."""
    import torch
    from PIL import Image, ImageOps
    seed_all(42)
    model, proc = load_model(str(ROOT / "base_model"), "sdpa", adapter, 384 * 32 * 32)
    model.eval()
    proc.tokenizer.padding_side = "left"
    prompt = (ROOT / "system_prompt.txt").read_text(encoding="utf-8")
    messages = [{"role": "system", "content": prompt},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": USER_TEXT}]}]
    prefix = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    def generate(chunk, limit):
        pics = []
        for r in chunk:
            with Image.open(Path(image_root) / r["image"]) as im:
                pics.append(ImageOps.exif_transpose(im).convert("RGB"))
        batch = proc(text=[prefix] * len(chunk), images=pics, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            ids = model.generate(**batch, do_sample=False, max_new_tokens=limit, use_cache=True)
        texts = proc.batch_decode(ids[:, batch["input_ids"].shape[-1]:], skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)
        return texts

    return infer_with_retries(rows, generate, audit_path, (OSError, torch.cuda.OutOfMemoryError))


def infer_with_retries(rows, generate, audit_path, recoverable=(OSError,)):
    import time
    out, t0 = [], time.perf_counter()
    with audit_path.open("x", encoding="utf-8", buffering=1) as log:
        for s in range(0, len(rows), BATCH):
            chunk = rows[s:s + BATCH]
            try:
                first = [checked_attempt(t) for t in generate(chunk, 900)]
            except recoverable as exc:
                first = [{"text": None, "parse_error": None, "schema_errors": [],
                          "generation_error": str(exc)} for _ in chunk]
            for r, attempt in zip(chunk, first, strict=True):
                attempts = [attempt]
                if not accepted(attempt):
                    try:
                        attempts.append(checked_attempt(generate([r], 1156)[0]))
                    except recoverable as exc:
                        attempts.append({"text": None, "parse_error": None, "schema_errors": [],
                                         "generation_error": str(exc)})
                final = attempts[-1]
                log.write(json.dumps(dict(sample_id=r.get("source_id", r["sample_id"]),
                                          image_id=r["sample_id"], attempts=attempts,
                                          success=accepted(final)), ensure_ascii=False) + "\n")
                if accepted(final):
                    out.append({"sample_id": r["sample_id"], "prediction": final["parsed"]})
            print(f"infer {s + len(chunk)}/{len(rows)} {time.perf_counter() - t0:.1f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-dir", type=Path)
    source.add_argument("--dev-source", type=Path)
    ap.add_argument("--audit", type=Path)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    work = Path(tempfile.mkdtemp(prefix="kw_"))
    audit = (a.audit or work / "attempts.jsonl").resolve()
    if audit.is_relative_to(a.output_dir.resolve()):
        ap.error("--audit must be outside the submission directory")
    audit.parent.mkdir(parents=True, exist_ok=True)
    print(f"Inference log: {audit}", flush=True)
    if a.dev_source:
        from scripts.dev_data import partitions, image_id
        from scripts.prepare_dataset import convert as training_row
        train, dev = partitions(a.dev_source)
        examples = [training_row(r) for r in train]
        inputs = [dict(sample_id=image_id(r), source_id=r["sample_id"], image=r["image"]) for r in dev]
    else:
        examples = load_rows(ROOT / "assets" / "train.jsonl")
        ids = [r["image_id"] for r in load_rows(a.input_dir / "manifest.jsonl")]
        images = {p.stem: p.name for p in (a.input_dir / "images").iterdir()}
        inputs = [dict(sample_id=i, image=f"images/{images[i]}") for i in ids]
    adapter = os.environ.get("KW_ADAPTER") or (None if a.dev_source else str(ROOT / "adapter"))
    valid = infer_batched(inputs, a.dev_source or a.input_dir, audit, adapter)
    final = {}
    if valid:
        out = work / "submission.jsonl"
        format_submission(valid, load_rows(ROOT / "assets" / "laws.jsonl"), examples, out)
        final = {r["sample_id"]: r["prediction"] for r in load_rows(out)}
    print(f"valid model outputs {len(valid)}/{len(inputs)}", flush=True)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / "submission.jsonl").write_text(
        "".join(json.dumps(convert(i, pred), ensure_ascii=False) + "\n" for i, pred in final.items()), encoding="utf-8")


if __name__ == "__main__":
    main()
