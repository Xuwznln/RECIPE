"""Convert an author-provided research checkpoint; run only on trusted files."""

import argparse
from recipe.checkpoints import convert

p = argparse.ArgumentParser()
p.add_argument("source")
p.add_argument("destination")
p.add_argument("--stage", choices=["generator", "reranker"], required=True)
p.add_argument("--dataset", choices=["retro", "ceder"], required=True)
a = p.parse_args()
print(convert(a.source, a.destination, a.stage, a.dataset))
