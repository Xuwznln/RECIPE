"""Shared configuration, deterministic execution, and aligned input loading."""

from pathlib import Path
from types import SimpleNamespace
import json, os, random
import numpy as np
import torch
from .data import prepare_data
from .env import ExpertEnv
from .chemistry import ChemistryPriorV2
from .descriptors import apply_anion_prior_mode


def seed_all(seed, deterministic=True):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.use_deterministic_algorithms(True, warn_only=True)


def candidate_args(config, workers=8, seed=20260504):
    return SimpleNamespace(
        top_m=config.get("top_m", 30),
        max_elems=12,
        eval_pool_cap=config.get("pool_cap", 15),
        eval_min_set_size=config.get("min_set_size", 2),
        eval_max_set_size=config.get("max_set_size", 5),
        use_hard_metal_filter=config.get("compatibility_filter", True),
        num_workers=workers,
        worker_chunk_size=4,
        seed=seed,
        list_size=config.get("list_size", 96),
        n_augment=config.get("augmentations", 2),
        hard_negative_fraction=0.25,
    )


def load_inputs(dataset, data_dir, cache_dir, probs_path=None):
    data = prepare_data(
        SimpleNamespace(
            dataset=dataset,
            data_path=str(Path(data_dir) / f"{dataset}_split.csv"),
            cache_dir=str(cache_dir),
        )
    )
    env = ExpertEnv(data["precursor_X"], max_precursors=8)
    prior = ChemistryPriorV2(
        env, data["precursor_id_mapping"], data["X_train"], data["y_train"]
    )
    apply_anion_prior_mode(prior, data["y_train"], "train_type_rate")
    probs = None
    if probs_path:
        with np.load(probs_path, allow_pickle=False) as z:
            probs = {s: z[s] for s in ["train", "val", "test"]}
        for split, values in probs.items():
            if (
                values.shape != data[f"y_{split}"].shape
                or not np.isfinite(values).all()
                or (values < 0).any()
                or (values > 1).any()
            ):
                raise ValueError(
                    f"Invalid or misaligned {split} probabilities: {values.shape}"
                )
    return data, env, prior, probs


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)
