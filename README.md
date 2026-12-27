# Imago training source · 20261214-121352-3b0cb5

This archival tag preserves the inputs to the study that trained Imago's original 23.05 MB ONNX model. The project used the name Compact during training. For the smaller distribution and adaptive assessment, see the [Imago release guide](https://github.com/sprice/bffm-xgb/blob/imago/docs/imago-release.md).

The study recorded Git HEAD [c6ff14e](https://github.com/sprice/bffm-xgb/commit/c6ff14e6d05ccc0deb1a102b144c0dce72752900). Seventeen frozen inputs differed from that revision. This snapshot restores the exact bytes of all 160 files listed in the study's [input manifest](training-inputs.json), including source, configuration, dependency locks and the existing synthetic test fixture. The separate training norms lock comes from the recorded commit and matches the study's environment digest. No respondent records, trained weights, checkpoints or runtime logs are included.

## Check the inputs

From the root of a clean Git checkout of this tag, run the following with Python 3.

```sh
python3 - <<'PYTHON'
import hashlib, json, pathlib
root = pathlib.Path(".")
manifest = (root / "training-inputs.json").read_bytes()
assert hashlib.sha256(manifest).hexdigest() == "6e8080885e4f87fc6f0dc91409c89ab08ad56c6a8b8c6a017f93077373aaa064"
files = json.loads(manifest)
files["artifacts/ipip_bffm_norms.json"] = "a8c7c1a0dac762bc47b5a36094ffb101696fcda45aae6a8c4f46c14fb2502bf5"
for name, digest in files.items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
print("Verified 160 training inputs and the norms lock.")
PYTHON
```

## Historical environment

The original run used Apple silicon, Python 3.14.11, Node.js v26.15.0 and npm 11.21.3. The training entry point in this tag is `make all`. It needs Git, Make, uv, Node.js with npm, OpenMP, network access for dependencies and the [OSPP IPIP-FFM archive](https://openpsychometrics.org/_rawdata/), and at least 8 GiB of free disk. Use a separate checkout for experiments. Hardware, parallel execution and environment differences may change results. The manifest verifies the source inputs. It does not guarantee byte-identical retraining.
