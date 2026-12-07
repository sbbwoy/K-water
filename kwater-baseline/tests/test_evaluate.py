import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate import SCHEMA, Draft202012Validator, metrics, read_submission
from scripts.common import accepted, checked_attempt
from main import convert, infer_with_retries

A, B = "a"*32, "b"*32


def row(key, *codes):
    level = {"likelihood": {"score": 1, "grade": "최하"}, "severity": {"score": 2, "grade": "중"},
             "risk": {"score": 2, "grade": "매우낮음"}}
    hazards = {code: dict(evidence="관찰 근거.", prevention="예방 조치.", risk_level=level) for code in codes}
    result = dict(schema_version="1.0", image_id=key, hazards=hazards,
                  status="hazard" if hazards else "no_visible_hazard")
    if not hazards:
        result["scene_evidence"] = "통로가 보인다."
    return result


class Scores(unittest.TestCase):
    def test_perfect(self):
        gold = {A: row(A, "other", "fall_height"), B: row(B)}
        m, _ = metrics(gold, gold)
        self.assertEqual((m["official_macro_f1"], m["quantitative_points"], m["exact_match"]), (1, 70, 1))

    def test_gold_only(self):
        m, _ = metrics({A: row(A, "other")}, {A: row(A)})
        self.assertEqual(m["official_macro_f1"], 0)

    def test_prediction_only_and_absent(self):
        m, rows = metrics({A: row(A, "other")}, {A: row(A, "other", "slip_trip")})
        self.assertEqual((m["active_codes"], m["official_macro_f1"]), (2, .5))
        self.assertIsNone(next(r for r in rows if r["code"] == "thermal_weather")["f1"])

    def test_multilabel_and_micro(self):
        gold = {A: row(A, "other", "fall_height"), B: row(B, "other")}
        pred = {A: row(A, "other"), B: row(B, "fall_height")}
        m, _ = metrics(gold, pred)
        self.assertAlmostEqual(m["micro_f1"], .4)
        self.assertAlmostEqual(m["official_macro_f1"], 1/3)
        self.assertEqual(m["exact_match"], 0)

    def test_false_alarm_on_negative(self):
        m, rows = metrics({A: row(A)}, {A: row(A, "fall_height")})
        self.assertEqual(next(r["fp"] for r in rows if r["code"] == "fall_height"), 1)
        self.assertEqual(m["official_macro_f1"], 0)

    def test_empty_union(self):
        m, _ = metrics({A: row(A)}, {A: row(A)})
        self.assertIsNone(m["official_macro_f1"])
        self.assertEqual(m["exact_match"], 1)

    def test_risk_errors(self):
        pred = row(A, "slip_trip")
        pred["hazards"]["slip_trip"]["risk_level"]["severity"]["score"] = 1
        m, _ = metrics({A: row(A, "slip_trip")}, {A: pred})
        self.assertEqual(m["risk"]["severity"], dict(mae=1, exact_rate=0))


class Submission(unittest.TestCase):
    def read(self, lines):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "submission.jsonl"
            path.write_text("\n".join(lines), encoding="utf-8")
            return read_submission(path, {A, B}, Draft202012Validator(json.loads(SCHEMA.read_text("utf-8"))))

    def test_missing_and_duplicates(self):
        pred, info = self.read([json.dumps(row(A))]*2)
        self.assertFalse(pred)
        self.assertEqual(info["duplicate_ids"], [A])
        self.assertEqual(info["missing_ids"], [B])
        m, _ = metrics({A: row(A), B: row(B, "other")}, pred)
        self.assertEqual((m["exact_match"], m["official_macro_f1"]), (0, 0))

    def test_strict_json_and_risk(self):
        bad = row(B, "other")
        bad["hazards"]["other"]["risk_level"]["risk"]["score"] = 3
        pred, info = self.read([json.dumps(row(A)), json.dumps(bad), '{"x":0,"x":1}', '{"x":NaN}'])
        self.assertEqual(set(pred), {A})
        self.assertEqual((info["json_valid_rate"], info["submission_valid_rate"]), (.5, .5))

    def test_parse_schema_and_real_negative(self):
        self.assertTrue(checked_attempt("{")["parse_error"])
        self.assertTrue(checked_attempt("{}")["schema_errors"])
        self.assertTrue(accepted(checked_attempt(json.dumps(dict(scene_state="no_visible_hazard",
                                                                hazards=[], scene_note="통로가 보인다.")))))
        with self.assertRaises(ValueError):
            convert(A, None)

    def test_retry_logs_recovery_and_omission(self):
        valid = json.dumps(dict(scene_state="no_visible_hazard", hazards=[], scene_note="통로가 보인다."))
        calls = []
        def generate(rows, limit):
            calls.append((len(rows), limit))
            if limit == 900:
                return ["{", "{}"]
            return [valid if rows[0]["sample_id"] == A else "broken"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "attempts.jsonl"
            results = infer_with_retries([dict(sample_id=A), dict(sample_id=B)], generate, path)
            audit = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["sample_id"] for r in results], [A])
        self.assertEqual(calls, [(2, 900), (1, 1156), (1, 1156)])
        self.assertEqual([r["success"] for r in audit], [True, False])
        self.assertEqual(audit[0]["attempts"][0]["text"], "{")
        self.assertTrue(audit[1]["attempts"][0]["schema_errors"])


if __name__ == "__main__":
    unittest.main()
