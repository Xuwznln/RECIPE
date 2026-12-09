from pathlib import Path
import argparse, hashlib, json

p = argparse.ArgumentParser(description="Verify release asset sizes and SHA256 digests")
p.add_argument("--manifest", type=Path, default=Path("assets/manifest.json"))
p.add_argument("--root", type=Path, default=Path("."))
a = p.parse_args()
files = json.loads(a.manifest.read_text())["files"]
for name, entry in files.items():
    path = a.root / name
    if not path.is_file():
        raise SystemExit(f"Missing: {path}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    if h.hexdigest() != entry["sha256"] or path.stat().st_size != entry["size"]:
        raise SystemExit(f"Checksum/size mismatch: {path}")
print(f"Verified {len(files)} files")
