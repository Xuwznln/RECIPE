from __future__ import annotations
from collections import Counter
import numpy as np
from .chemistry import ChemistryPriorV2


def apply_anion_prior_mode(
    chem_prior: ChemistryPriorV2, y_train: np.ndarray, mode: str
) -> dict[str, float]:
    """Replace manual leavability with train-only type statistics when requested."""
    if mode == "manual":
        return {}

    type_scores: dict[str, float]
    all_types = set(chem_prior.precursor_type.values())

    if mode == "zero":
        type_scores = {ptype: 0.0 for ptype in all_types}
    else:
        type_occ = Counter()
        type_vocab = Counter(chem_prior.precursor_type.values())
        for row in y_train:
            for pid in np.where(row > 0)[0].tolist():
                type_occ[chem_prior.precursor_type.get(int(pid), "other")] += 1
        all_types |= set(type_occ)

        raw = {}
        if mode == "train_type_freq":
            for ptype in all_types:
                raw[ptype] = np.log1p(type_occ.get(ptype, 0))
        elif mode == "train_type_rate":
            for ptype in all_types:
                # Average positive use per precursor of this type, with light smoothing.
                raw[ptype] = np.log1p(
                    (type_occ.get(ptype, 0) + 1.0) / (type_vocab.get(ptype, 0) + 2.0)
                )
        else:
            raise ValueError(f"Unknown anion_prior_mode: {mode}")

        max_raw = max(raw.values()) if raw else 1.0
        type_scores = {
            ptype: float(val / max_raw) if max_raw > 0 else 0.0
            for ptype, val in raw.items()
        }

    for pid, ptype in chem_prior.precursor_type.items():
        chem_prior.precursor_leavability[pid] = type_scores.get(ptype, 0.0)
    return type_scores


def descriptor_mask(dataset):
    if dataset == "retro":
        return None
    if dataset != "ceder":
        raise ValueError(dataset)
    mask = np.zeros(374, dtype=np.float32)
    # Final whitelist is base362 + train-derived + stoichiometry + type-consistency.
    mask[list(range(362)) + [365, 367, 370, 364, 366]] = 1
    return mask


def mask_descriptors(data, dataset):
    mask = descriptor_mask(dataset)
    if mask is not None:
        data["feats"] = data["feats"] * mask
    return data
