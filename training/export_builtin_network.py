"""Write the built-in MLPs as a `gew_network_v1` file (an example of the import format).

The file reproduces the MLP component of the built-in ensemble, so importing it and selecting the
model gives MLP-only predictions: a quick way to try `import_network` end to end and a reference for
the layout your own trained network must be exported to.

Your own network (any framework) must produce, for each property key:
  x_mean[29], x_std[29]   mean and standard deviation of the 29 features used to standardise the input
  y_mean, y_std           mean and standard deviation of the target
  w1[29][hidden]          input -> hidden weights, laid out [input][hidden]
  b1[hidden], w2[hidden], b2
  prediction = (tanh(((x - x_mean) / x_std) @ w1 + b1) @ w2 + b2) * y_std + y_mean
The 29 features are `all_features` in data/trained_models.json (20 oxides in mol%, then 9 ratios).

Run: python training/export_builtin_network.py [output.json]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "examples" / "gew_network_from_builtin.json"
models = json.loads((ROOT / "data" / "trained_models.json").read_text(encoding="utf-8"))["models"]
props = {}
for key, m in models.items():
    p = dict(m["mlp"])
    p["metrics"] = {
        "n_samples": m["n_samples"],
        "validation": "copy of the built-in MLP; the numbers of the built-in ensemble are in training/TRAINING_REPORT.md and do not describe the MLP alone",
    }
    props[key] = p
doc = {
    "format": "gew_network_v1",
    "name": "Copy of the built-in MLPs (example)",
    "description": "Example of the import format: the MLP component of the built-in ensemble.",
    "trained_by": "training/train_glass_models.py (built-in model), exported by training/export_builtin_network.py",
    "properties": props,
}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB, {len(props)} properties)")
