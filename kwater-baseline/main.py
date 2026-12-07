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

from risk_schema import validate_prediction  # noqa: E402
from scripts.common import load_model, load_rows, parse_prediction, schema_errors, seed_all, write_jsonl  # noqa: E402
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


def infer_batched(rows, image_root):
    """Same model, adapter, prompt, image size and greedy decoding as scripts/infer.py, 8 photos per generate call."""
    import time
    import torch
    from PIL import Image, ImageOps
    seed_all(42)
    model, proc = load_model(str(ROOT / "base_model"), "sdpa", os.environ.get("KW_ADAPTER", str(ROOT / "adapter")), 384 * 32 * 32)
    model.eval()
    proc.tokenizer.padding_side = "left"
    prompt = (ROOT / "system_prompt.txt").read_text(encoding="utf-8")
    messages = [{"role": "system", "content": prompt},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": USER_TEXT}]}]
    prefix = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    out, t0 = [], time.perf_counter()
    for s in range(0, len(rows), BATCH):
        chunk = rows[s:s + BATCH]
        pics = []
        for r in chunk:
            with Image.open(Path(image_root) / r["image"]) as im:
                pics.append(ImageOps.exif_transpose(im).convert("RGB"))
        batch = proc(text=[prefix] * len(chunk), images=pics, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            ids = model.generate(**batch, do_sample=False, max_new_tokens=900, use_cache=True)
        texts = proc.batch_decode(ids[:, batch["input_ids"].shape[-1]:], skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)
        for r, text in zip(chunk, texts):
            obj, error = parse_prediction(text)
            errors = [] if error else schema_errors(obj)
            out.append({"sample_id": r["sample_id"], "prediction": {} if error or errors else obj})
        print(f"infer {s + len(chunk)}/{len(rows)} {time.perf_counter() - t0:.1f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    ids = [json.loads(l)["image_id"] for l in (a.input_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    images = {p.stem: p.name for p in (a.input_dir / "images").iterdir()}
    work = Path(tempfile.mkdtemp(prefix="kw_"))
    rows = infer_batched([{"sample_id": i, "image": f"images/{images[i]}"} for i in ids], a.input_dir)
    valid = [r for r in rows if not validate_prediction(r.get("prediction"))]
    final = {}
    if valid:
        out = work / "submission.jsonl"
        format_submission(valid, load_rows(ROOT / "assets" / "laws.jsonl"), load_rows(ROOT / "assets" / "train.jsonl"), out)
        final = {r["sample_id"]: r["prediction"] for r in load_rows(out)}
    print(f"valid model outputs {len(valid)}/{len(rows)}", flush=True)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / "submission.jsonl").write_text(
        "".join(json.dumps(convert(i, final.get(i)), ensure_ascii=False) + "\n" for i in ids), encoding="utf-8")


if __name__ == "__main__":
    main()
