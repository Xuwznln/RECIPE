# Release validation

Validation was performed on NVIDIA A100-SXM4-80GB GPUs with Python 3.11, PyTorch 2.7.1/CUDA 12.6. Exact dependency versions are recorded in `environment.txt`.

- Converted all three generator and all three reranker seeds for each dataset.
- Compared generator probabilities on the first 32 test targets per dataset and seed: maximum absolute difference was zero.
- Compared candidate lists and descriptor arrays with the research implementation on the first 16 test targets: exact equality.
- Compared reranker scores and Top-20 ordering on those targets for each seed. Removing inactive zero-input channels creates small floating-point score differences (reported per seed), with identical Top-20 ordering in this comparison.
- Evaluated all 2,558 Retro and 2,934 Ceder test targets using all three converted reranker checkpoints and full-list inference. Full-precision metrics and sample standard deviations are in `results/retro.json` and `results/ceder.json`.
- Ran generator and reranker training smoke checks for both datasets, including backward, checkpoint selection, save/load, and probability export.
- Ran a target-formula prediction through the public CLI.
- Ran unit tests for the Ceder mask, full-denominator rank accounting, model gradients, and checkpoint round trips. Checked for undefined names and syntax errors.

Retro's release metrics agree with the stored A100 full-list rerun: C@1 71.931196, C@5 87.907219, C@10 91.230128, C@20 93.497524, and MRR 0.78771625. The primary C@1, C@20, and Combo MRR figures round to the reported paper values for both datasets.

Smoke tests establish that the training paths execute; they are not new full training reproductions. The release's initialization differences are explained in `reproduction.md`.
