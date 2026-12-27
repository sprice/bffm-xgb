"""Imago by Superfive. Offline Big Five scoring. Run this file to check the supplied synthetic examples."""

import hashlib
import json
from bisect import bisect_left
from itertools import product
from math import erf, sqrt
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent


class Imago:
    def __init__(self, directory=HERE):
        path = Path(directory)
        self.config = json.loads((path / "config.json").read_text())
        model = (path / "model.onnx").read_bytes()
        if hashlib.sha256(model).hexdigest() != self.config["model_sha256"]:
            raise ValueError("model.onnx does not match config.json")
        questions = (path / "questionnaire.json").read_bytes()
        if hashlib.sha256(questions).hexdigest() != self.config["questionnaire_sha256"]:
            raise ValueError("questionnaire.json does not match config.json")
        self.questionnaire = json.loads(questions)
        rules = (path / "adaptive.json").read_bytes()
        if hashlib.sha256(rules).hexdigest() != self.config["adaptive_sha256"]:
            raise ValueError("adaptive.json does not match config.json")
        self.adaptive = json.loads(rules)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])

    def predict(self, form: str, responses: dict[str, int]) -> dict:
        """Pass the original 1–5 answers by item ID, with no reverse scoring."""
        forms = self.questionnaire["forms"]
        if form not in forms:
            raise ValueError("Use start_adaptive for the adaptive assessment")
        return self._score(form, responses, forms[form]["items"])

    def start_adaptive(self, responses: dict[str, int]):
        """Return the five question IDs and a scorer bound to these initial answers."""
        first = responses.copy()
        initial = self.predict("mini_ipip", first)
        domains = self.config["domains"]
        policy = self.adaptive
        gains = []
        for d in domains:
            rule = policy["traits"][d]
            width = round(10 * (initial[d]["upper"] - initial[d]["lower"]))
            gains.append(rule["gains"][bisect_left(rule["upper_bounds"], width)])
        choices = product(range(policy["cap"] + 1), repeat=len(domains))
        counts = max(
            (c for c in choices if sum(c) == policy["budget"]),
            key=lambda c: sum(row[n] for row, n in zip(gains, c, strict=True)),
        )
        ids = tuple(
            policy["traits"][d]["ranked"][j]
            for j in range(policy["cap"])
            for d, n in zip(domains, counts, strict=True)
            if j < n
        )

        def finish(extra: dict[str, int]):
            if set(extra) != set(ids):
                raise ValueError("Supply exactly the five selected follow-up answers")
            return self._score("adaptive_25", first | extra, [*first, *ids])

        return ids, finish

    def _score(self, form, responses, required):
        if set(responses) != set(required):
            raise ValueError("Supply exactly the required IDs")
        config = self.config
        x = np.full((1, 50), np.nan, dtype=np.float32)
        for i, key in enumerate(config["input"]["feature_names"]):
            if key in responses:
                answer = responses[key]
                if type(answer) is not int or not 1 <= answer <= 5:
                    raise ValueError(f"Expected an integer from 1 to 5 for {key}")
                reverse = self.questionnaire["items"][key]["reverse_keyed"]
                x[0, i] = 6 - answer if reverse else answer

        raw = self.session.run(["scores"], {"input": x})[0].reshape(5, 3)
        if not np.isfinite(raw).all():
            raise ValueError("Invalid model output")
        result = {}
        for d, values in zip(config["domains"], raw, strict=True):
            norms = config["norms"][d]
            z = (values.astype(float) - norms["mean"]) / norms["sd"]
            lo, mid, hi = sorted(50 * (1 + erf(v / sqrt(2))) for v in z)
            scale = config["interval_scales"][form][d]
            if scale != 1:
                half = (hi - lo) * scale / 2
                lo, hi = max(0, mid - half), min(100, mid + half)
            result[d] = dict(percentile=round(mid, 1), lower=round(lo, 1), upper=round(hi, 1))
        return result


if __name__ == "__main__":
    model = Imago()
    cases = json.loads((HERE / "test-vectors.json").read_text())
    for case in cases:
        if case["form"] == "adaptive_25":
            ids, finish = model.start_adaptive(case["responses"])
            if list(ids) != list(case["followups"]):
                raise ValueError(f"Follow-up mismatch for {case['name']}")
            actual = finish(case["followups"])
        else:
            actual = model.predict(case["form"], case["responses"])
        if actual != case["expected"]:
            raise ValueError(f"Example mismatch for {case['name']}")
    print(json.dumps(cases[0]["expected"], indent=2))
    print(f"Verified {len(cases)} synthetic profiles")
