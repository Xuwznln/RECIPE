"""Validate and copy an existing paper split without resplitting or renumbering IDs."""

from pathlib import Path
import argparse, hashlib, json, shutil
import pandas as pd
from recipe.data import parse_precursor_ids

p = argparse.ArgumentParser()
p.add_argument("--dataset", choices=["retro", "ceder"], required=True)
p.add_argument("--source-dir", type=Path, required=True)
p.add_argument("--output-dir", type=Path, default=Path("data"))
a = p.parse_args()
src = a.source_dir / f"{a.dataset}_split.csv"
ids = a.source_dir / f"{a.dataset}_precursor_id.json"
df = pd.read_csv(src)
vocab = json.loads(ids.read_text())
assert {"target", "precursor_ids", "type"} <= set(df.columns), (
    "Missing required columns"
)
assert sorted(map(int, vocab)) == list(range(len(vocab))), (
    "IDs must be contiguous and zero-based"
)
assert set(df["type"]) == {"train", "val", "test"}, (
    "Expected fixed train/val/test split"
)
for value in df["precursor_ids"]:
    row = parse_precursor_ids(value)
    assert row and all(str(i) in vocab for i in row), "Empty or out-of-vocabulary label"
a.output_dir.mkdir(parents=True, exist_ok=True)
manifest = {
    "dataset": a.dataset,
    "split_sizes": df["type"].value_counts().to_dict(),
    "vocabulary_size": len(vocab),
    "files": {},
}
for path in [src, ids]:
    dest = a.output_dir / path.name
    if path.resolve() != dest.resolve():
        shutil.copyfile(path, dest)
    manifest["files"][path.name] = hashlib.sha256(dest.read_bytes()).hexdigest()
(a.output_dir / f"{a.dataset}_manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)
print(json.dumps(manifest, indent=2))
