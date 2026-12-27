"""Build the public Imago interface from a frozen study and a verified graph."""

import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from lib.constants import DOMAIN_DISPLAY_LABELS, DOMAINS, ITEM_COLUMNS, ITEM_TEXTS, REVERSE_KEYED
from lib.imago import sha
from lib.imago_adaptive import BUDGET, CAPS, allocate, gains_for
from lib.imago_identity import (
    DEVELOPER,
    DISPLAY_NAME,
    MODEL_ID,
    RELEASE_CANDIDATE,
    REPO,
    SOURCE_REPO,
    WEBSITE,
)
from python.inference import IPIPBFFMPredictor

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "templates/imago"
EXAMPLES = ROOT / "examples/imago"
FILES = (
    "model.onnx",
    "config.json",
    "questionnaire.json",
    "adaptive.json",
    "test-vectors.json",
    "example.py",
    "example.ts",
    "README.md",
    "NOTICES.md",
    "LICENSE",
)
REGIMES = {
    "adaptive_25": "sparse_20_balanced",
    "mini_ipip": "sparse_20_balanced",
    "bffm_50": "full_50",
}


def read(path: Path):
    return json.loads(path.read_text())


def encoded(value):
    return json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n"


def questionnaire(run: Path, config: dict):
    mapping = read(run / "artifacts/mini_ipip_mapping.json")["items"]
    mini = [item["id"] for item in mapping]
    if (
        mini != config["primary_form"]["items"]
        or len(set(mini)) != 20
        or len(mini) != 20
        or any(sum(key.startswith(d) for key in mini) != 4 for d in DOMAINS)
    ):
        raise ValueError("Expected the accepted Mini-IPIP item mapping")
    # Only the archive and CSV are part of the download checkpoint.
    # Use the verified archive even when the extracted codebook is absent.
    with ZipFile(run / "data/raw/IPIP-FFM-data-8Nov2018.zip") as archive:
        codebook = archive.read("IPIP-FFM-data-8Nov2018/codebook.txt").decode()
    prompts = {
        k.lower(): v.strip() for k, v in re.findall(r"^([A-Z]{3}\d+)\t(.+)$", codebook, re.M)
    }
    if prompts != ITEM_TEXTS or "1=Disagree, 3=Neutral, 5=Agree" not in codebook:
        raise ValueError("Questionnaire differs from the training codebook")
    info = read(run / "data/processed/canonical_v1/item_info.json")["itemPool"]
    keys = {i["id"]: i["isReverseKeyed"] for i in info}
    items = {}
    for key in ITEM_COLUMNS:
        d = key[:3]
        reverse = int(key[3:]) in REVERSE_KEYED[d.upper()]
        if keys[key] != reverse:
            raise ValueError(f"Key direction changed for {key}")
        items[key] = dict(text=ITEM_TEXTS[key], domain=d, reverse_keyed=reverse)
    for item in mapping:
        original = items[item["id"]]
        if any(item[k] != original[k] for k in ("text", "reverse_keyed")):
            raise ValueError("Mini-IPIP prompt or key direction changed")
    # Preserve OSPP's interleaved order for the full inventory. Interleave the
    # short form by domain too, independently of the ONNX feature positions.
    full = [f"{d}{n}" for n in range(1, 11) for d in DOMAINS]
    by_domain = [[k for k in mini if k.startswith(d)] for d in DOMAINS]
    short = [k for row in zip(*by_domain, strict=True) for k in row]
    return dict(
        language="en",
        instructions="Rate how much you agree with each statement about yourself. Choose one answer for every item.",
        response_scale=dict(
            minimum=1, maximum=5, anchors={"1": "Disagree", "3": "Neutral", "5": "Agree"}
        ),
        forms=dict(
            mini_ipip=dict(name="Mini-IPIP", items=short),
            bffm_50=dict(name="IPIP Big-Five Factor Markers", items=full),
        ),
        items=items,
    )


def public_config(source: dict, version: str, model_hash: str):
    outputs = [f"{d}_{q}" for d in DOMAINS for q in ("q05", "q50", "q95")]
    if (
        source["domains"] != DOMAINS
        or source["outputs"] != outputs
        or source["input"]["feature_names"] != ITEM_COLUMNS
        or source["scores_output"] != "scores"
    ):
        raise ValueError("Unexpected Imago input or output order")
    return dict(
        model_name=MODEL_ID,
        model_display_name=DISPLAY_NAME,
        developer=DEVELOPER,
        website=WEBSITE,
        version=version,
        model_file="model.onnx",
        model_sha256=model_hash,
        domains=DOMAINS,
        domain_labels=DOMAIN_DISPLAY_LABELS,
        input=dict(
            name="input",
            shape=[None, 50],
            dtype="float32",
            feature_names=ITEM_COLUMNS,
            missing_value="NaN",
            reverse_scoring="before inference, 6 minus response for reverse_keyed items",
        ),
        output=dict(
            name="scores",
            shape=[None, 15],
            dtype="float32",
            columns=outputs,
            units="raw domain means",
            nominal_range=[1, 5],
        ),
        norms=source["norms"],
        nominal_coverage=0.90,
        interval_scales={
            form: {d: source["calibration"][regime][d]["scale_factor"] for d in DOMAINS}
            for form, regime in REGIMES.items()
        },
    )


def validate_policy(policy: dict, bank: dict):
    mini = set(bank["forms"]["mini_ipip"]["items"])
    if (
        policy["version"] != 1
        or policy["initial_form"] != "mini_ipip"
        or policy["budget"] != BUDGET
        or policy["cap"] not in CAPS
        or set(policy["traits"]) != set(DOMAINS)
    ):
        raise ValueError("Invalid adaptive assessment definition")
    for d, rule in policy["traits"].items():
        remaining = {key for key in ITEM_COLUMNS if key.startswith(d)} - mini
        bounds = rule["upper_bounds"]
        if (
            len(rule["ranked"]) != 6
            or set(rule["ranked"]) != remaining
            or bounds != sorted(set(bounds))
            or any(type(b) is not int or not 0 <= b < 1000 for b in bounds)
            or len(rule["gains"]) != len(bounds) + 1
            or any(
                len(row) != BUDGET + 1 or row[0] != 0 or any(type(g) is not int for g in row)
                for row in rule["gains"]
            )
        ):
            raise ValueError(f"Invalid adaptive rules for {d}")


def vectors(run: Path, bank: dict, policy: dict):
    # Independent oracle using the original, unoptimized export and project scorer.
    scorer = IPIPBFFMPredictor(run / "output/reference")
    result = []
    for form, definition in bank["forms"].items():
        ids = definition["items"]
        for label, values in (
            ("mixed", [1, 4, 5, 2, 4, 2, 5, 1, 3, 3] * 5),
            ("neutral", [3] * 50),
            ("agree", [5] * 50),
            ("disagree", [1] * 50),
            ("high", [1 if bank["items"][k]["reverse_keyed"] else 5 for k in ids]),
            ("low", [5 if bank["items"][k]["reverse_keyed"] else 1 for k in ids]),
        ):
            answers = dict(zip(ids, values[: len(ids)], strict=True))
            keyed: dict[str, float] = {
                k: 6 - v if bank["items"][k]["reverse_keyed"] else v for k, v in answers.items()
            }
            prediction = scorer.predict(keyed)
            expected = {}
            for d in DOMAINS:
                v = prediction[d]["percentile"]
                expected[d] = dict(percentile=v["q50"], lower=v["q05"], upper=v["q95"])
            result.append(
                dict(name=f"{form}-{label}", form=form, responses=answers, expected=expected)
            )
    # Route from the original graph's initial percentiles using the batch evaluator.
    for case in list(result):
        if case["form"] != "mini_ipip":
            continue
        q = np.array(
            [[[case["expected"][d][k] for k in ("lower", "percentile", "upper")] for d in DOMAINS]]
        )
        counts = allocate(gains_for(policy, q), policy["cap"])[0]
        ids = [
            policy["traits"][d]["ranked"][j]
            for j in range(policy["cap"])
            for d, n in zip(DOMAINS, counts, strict=True)
            if j < n
        ]
        extra = dict(zip(ids, [2, 5, 3, 1, 4], strict=True))
        keyed = {
            k: 6 - v if bank["items"][k]["reverse_keyed"] else v
            for k, v in (case["responses"] | extra).items()
        }
        prediction = scorer.predict(keyed)
        expected = {}
        for d in DOMAINS:
            v = prediction[d]["percentile"]
            expected[d] = dict(percentile=v["q50"], lower=v["q05"], upper=v["q95"])
        result.append(
            dict(
                name=case["name"].replace("mini_ipip", "adaptive_25"),
                form="adaptive_25",
                responses=case["responses"],
                followups=extra,
                expected=expected,
            )
        )
    return result


def render(template: str, sections: dict[str, str]):
    """Keep prose in Markdown and reject stale or missing section names."""
    for key, value in sections.items():
        begin, end = f"<!-- BEGIN:{key} -->", f"<!-- END:{key} -->"
        if (
            template.count(begin) != 1
            or template.count(end) != 1
            or begin + "\n" + end not in template
        ):
            raise ValueError(f"Expected one empty template section for {key}")
        template = template.replace(begin + "\n" + end, value)
    if re.search(r"<!-- (BEGIN|END):|\{\{", template):
        raise ValueError("Unresolved release template field")
    return template


def model_card(
    config: dict, bank: dict, cases: list, checks: dict, size: int, train: int, *, training_inputs: str
):
    version = config["version"]
    tag = f"imago-v{version}"
    title = f"Version {version}"
    if RELEASE_CANDIDATE is not None:
        tag += f"-rc.{RELEASE_CANDIDATE}"
        title += f" · Release candidate {RELEASE_CANDIDATE}"
    source = f"[Evaluation and packaging code ({tag})](https://github.com/{SOURCE_REPO}/tree/{tag})"
    # Only link an archived study when the frozen input manifest matches it.
    if training_inputs == "6e8080885e4f87fc6f0dc91409c89ab08ad56c6a8b8c6a017f93077373aaa064":
        source += (
            " · [Original training source and checksums]"
            f"(https://github.com/{SOURCE_REPO}/tree/imago-training-20261214-121352-3b0cb5)"
        )
    metrics = checks["metrics"]
    full = metrics["full"]
    models = (
        ("mini", "Imago 20"),
        ("fixed25", "Fixed 25 control"),
        ("adaptive25", "Imago Adaptive 25"),
        ("full", "Imago Full 50"),
    )
    lines = [
        f"We compared predictions for {checks['rows']:,} held-out respondents with their conventionally scored 50-item percentiles. "
        "We pooled each person's five trait scores across respondents to calculate mean absolute error, the percentage within 10 points and Pearson r before rounding for display.",
        "",
        "| Method | Mean absolute error (points) | Within 10 points | People with any error over 20 points | Pearson r |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label in (("conventional", "Mini-IPIP baseline (training sample norms)"), *models):
        v = metrics[key]
        lines.append(
            f"| {label} | {v['mae']:.2f} | {v['within10']:.2%} | {checks['any_error_over_20'][key]:.2%} | {v['r']:.5f} |"
        )
    lines += [
        "",
        f"With all 50 answers, **{full['within1']:.2%} of Imago estimates were within one percentile point** "
        f"of the conventional score. The average absolute difference was {full['mae']:.2f} points.",
    ]
    ranges = [
        "| Method | Mean interval width (points) | Coverage | Coverage after rounding | Mean absolute error after rounding (points) |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label in models:
        v = metrics[key]
        rounded = checks["rounded_metrics"][key]
        ranges.append(
            f"| {label} | {v['width']:.2f} | {v['coverage']:.2%} | {rounded['coverage']:.2%} | {rounded['mae']:.2f} |"
        )
    lines += [
        "",
        "### What does adaptive selection add?",
        "",
        "Both 25-item forms use the same model and start with the same 20 items. Fixed 25 adds the first ranked question for each trait. "
        f"Adaptive 25 allocates five follow-ups based on the initial answers, with a maximum of {checks['adaptive']['cap']} per trait. "
        "It aims to reduce average error across all five traits. The table shows mean absolute error in percentile points.",
        "",
        "| Trait | Imago 20 error | Fixed 25 error | Adaptive 25 error | Adaptive 25 interval coverage (unrounded) |",
        "|---|---:|---:|---:|---:|",
    ]
    changes: dict[str, list[str]] = {"lower": [], "higher": []}
    for d, v in metrics["traits"].items():
        fixed = metrics["fixed25_traits"][d]["mae"]
        adaptive = metrics["adaptive25_traits"][d]
        label = DOMAIN_DISPLAY_LABELS[d]
        lines.append(
            f"| {label} | {v['mae']:.2f} | {fixed:.2f} | {adaptive['mae']:.2f} | {adaptive['coverage']:.2%} |"
        )
        # Only describe differences visible at the table's precision.
        if round(adaptive["mae"], 2) != round(fixed, 2):
            changes["lower" if adaptive["mae"] < fixed else "higher"].append(label)
    comparisons = []
    for direction, traits in changes.items():
        if traits:
            names = ", ".join(traits[:-1]) + " and " + traits[-1] if len(traits) > 1 else traits[0]
            comparisons.append(f"{direction} error for {names}")
    if comparisons:
        lines += ["", "Compared with Fixed 25, Adaptive 25 had " + " but ".join(comparisons) + "."]
    sample = [
        "The first synthetic Mini-IPIP example gives the following percentiles.",
        "",
        "| Trait | Estimate | Lower | Upper |",
        "|---|---:|---:|---:|",
    ]
    for d, v in cases[0]["expected"].items():
        sample.append(
            f"| {DOMAIN_DISPLAY_LABELS[d]} (`{d}`) | {v['percentile']:.1f} | {v['lower']:.1f} | {v['upper']:.1f} |"
        )
    return render(
        (TEMPLATES / "README.md").read_text(),
        dict(
            identity=(
                f"# {config['model_display_name']}\n\n"
                f"**A Big Five personality model by [{config['developer']}]({config['website']}).**"
            ),
            release_facts=f"**{title}** · {size / 1e6:.2f} MB model · {train:,} training respondents · English · CPU inference",
            source=source,
            download=(
                f"Download [{REPO}](https://huggingface.co/{REPO}) into a fresh folder and "
                "open a terminal there. Install dependencies for one of the two examples. "
                "After setup, scoring runs locally without a network connection."
            ),
            quickstart="""**Python 3.14**

```sh
python -m pip install numpy==2.4.2 onnxruntime==1.24.1
python example.py
```

**Node.js 22.18 or newer** in an ES module project

```sh
npm init -y
npm pkg set type=module
npm install onnxruntime-node@1.24.1
node example.ts
```""",
            forms="\n".join(
                f"- `{f}` uses {len(spec['items'])} items from {spec['name']}."
                for f, spec in bank["forms"].items()
            ),
            result="\n".join(sample),
            performance="\n".join(lines),
            intervals="\n".join(ranges),
            interface="""1. Use a CPU runtime supporting `ai.onnx.ml` version 5 TreeEnsemble. The examples use sequential, single-threaded ONNX Runtime.
2. **Reverse score exactly once before calling ONNX.** For items marked `reverse_keyed`, use `6 − answer`. The examples already do this.
3. Build a float32 tensor named `input` with shape `[N, 50]` in `config.json` feature order. Fill unasked positions with NaN. Supply all answers for the chosen form.
4. Read `scores` with shape `[N, 15]`. Each consecutive triplet estimates the 5th, 50th and 95th quantiles of a raw ten-item domain mean. Follow `output.columns` for the exact order.
5. Convert each value to a percentile with `100 × Φ((value − mean) / sd)` using the standard normal CDF and the domain's training norms. Sort the triplet. When the form's scale differs from one, center the scaled width on the middle estimate and clip the bounds to 0–100. Round last.""",
        ),
    )


def documents(run: Path, version: str, model: Path, checks: dict) -> dict[str, bytes]:
    source = read(run / "output/reference/config.json")
    bank = questionnaire(run, source)
    config = public_config(source, version, sha(model))
    policy = checks["adaptive"]
    validate_policy(policy, bank)
    rules = encoded(policy)
    config["adaptive_sha256"] = hashlib.sha256(rules.encode()).hexdigest()
    questions = encoded(bank)
    config["questionnaire_sha256"] = hashlib.sha256(questions.encode()).hexdigest()
    cases = vectors(run, bank, policy)
    ts = (EXAMPLES / "example.ts").read_text()
    marker = 'import { standardNormalCDF } from "../../typescript/erf.ts";'
    if ts.count(marker) != 1:
        raise ValueError("Missing TypeScript CDF import")
    files = {
        "config.json": encoded(config),
        "questionnaire.json": questions,
        "adaptive.json": rules,
        "test-vectors.json": encoded(cases),
        "example.py": (EXAMPLES / "example.py").read_text(),
        "example.ts": ts.replace(marker, (ROOT / "typescript/erf.ts").read_text()),
        "LICENSE": "Model, configuration and synthetic vectors: CC0 1.0 Universal\nhttps://creativecommons.org/publicdomain/zero/1.0/legalcode\n\nExample code and documentation\n\n"
        + (ROOT / "LICENSE.md").read_text(),
        "NOTICES.md": (TEMPLATES / "NOTICES.md").read_text(),
        "README.md": model_card(
            config,
            bank,
            cases,
            checks,
            model.stat().st_size,
            source["provenance"]["n_train_original"],
            training_inputs=sha(run / "inputs.json"),
        ),
    }
    return {name: value.encode() for name, value in files.items()}
