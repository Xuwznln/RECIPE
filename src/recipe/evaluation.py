from __future__ import annotations
import logging
import numpy as np
import torch

logger = logging.getLogger(__name__)


def target_presence(target_elem, target_mask):
    out = torch.zeros(target_elem.size(0), 118, device=target_elem.device)
    idx = (target_elem.long() - 1).clamp(min=0, max=117)
    out.scatter_(1, idx, target_mask.float())
    return out


def score_sample(model, sample, device, chunk=512):
    scores_all = []
    target_elem = torch.as_tensor(sample["target_elem"], device=device)
    target_frac = torch.as_tensor(
        sample["target_frac"], dtype=torch.float32, device=device
    )
    target_mask = torch.as_tensor(
        sample["target_mask"], dtype=torch.bool, device=device
    )
    for start in range(0, sample["feats"].shape[0], chunk):
        end = min(start + chunk, sample["feats"].shape[0])
        feats = torch.as_tensor(
            sample["feats"][start:end], dtype=torch.float32, device=device
        )
        ce = torch.as_tensor(sample["cand_elem"][start:end], device=device)
        cf = torch.as_tensor(
            sample["cand_frac"][start:end], dtype=torch.float32, device=device
        )
        cm = torch.as_tensor(
            sample["cand_mask"][start:end], dtype=torch.bool, device=device
        )
        sizes = torch.as_tensor(
            sample["sizes"][start:end], dtype=torch.float32, device=device
        )
        cc = torch.as_tensor(
            sample["cand_charge"][start:end], dtype=torch.float32, device=device
        )
        scores, _ = model(
            feats, target_elem, target_frac, target_mask, ce, cf, cm, sizes, cc
        )
        scores_all.append(scores.squeeze(0).detach().cpu().numpy())
    scores = np.concatenate(scores_all)
    if not np.isfinite(scores).all():
        bad = int((~np.isfinite(scores)).sum())
        raise FloatingPointError(f"Stage-2 produced {bad} non-finite candidate scores")
    return scores


@torch.no_grad()
def evaluate(model, cache, full_n, device, chunk=512, label="test"):
    model.eval()
    ks = [1, 3, 5, 10, 20]
    hits = {k: 0 for k in ks}
    average_tie_hits = {k: 0 for k in ks}
    worst_tie_hits = {k: 0 for k in ks}
    valid = 0
    rr_sum = 0.0
    average_tie_rr_sum = 0.0
    worst_tie_rr_sum = 0.0
    ranks = []
    correct_score_tie_sizes = []
    for i, sample in enumerate(cache, 1):
        ci = sample["correct_idx"]
        if ci is None:
            continue
        valid += 1
        scores = score_sample(model, sample, device, chunk)
        correct_score = scores[ci]
        rank = int(np.sum(scores > correct_score))
        tie_size = int(np.sum(scores == correct_score))
        rank_1based = rank + 1
        average_tie_rank = rank + (tie_size + 1.0) / 2.0
        worst_tie_rank = rank + tie_size
        rr_sum += 1.0 / rank_1based
        average_tie_rr_sum += 1.0 / average_tie_rank
        worst_tie_rr_sum += 1.0 / worst_tie_rank
        ranks.append(rank_1based)
        correct_score_tie_sizes.append(tie_size)
        for k in ks:
            if rank < k:
                hits[k] += 1
            if average_tie_rank <= k:
                average_tie_hits[k] += 1
            if worst_tie_rank <= k:
                worst_tie_hits[k] += 1
        if i % 200 == 0:
            logger.info("  %s eval %d/%d", label, i, len(cache))
    metrics = {}
    for k in ks:
        metrics[f"combo_{k}_valid"] = hits[k] / max(valid, 1) * 100
        metrics[f"combo_{k}_full"] = hits[k] / max(full_n, 1) * 100
        metrics[f"combo_{k}_full_tie_average"] = (
            average_tie_hits[k] / max(full_n, 1) * 100
        )
        metrics[f"combo_{k}_full_tie_worst"] = worst_tie_hits[k] / max(full_n, 1) * 100
    metrics["valid"] = valid
    metrics["full_denominator"] = full_n
    metrics["combo_mrr_valid"] = rr_sum / max(valid, 1)
    metrics["combo_mrr_full"] = rr_sum / max(full_n, 1)
    metrics["combo_mrr_full_tie_average"] = average_tie_rr_sum / max(full_n, 1)
    metrics["combo_mrr_full_tie_worst"] = worst_tie_rr_sum / max(full_n, 1)
    metrics["mean_rank_valid"] = float(np.mean(ranks)) if ranks else 0.0
    metrics["median_rank_valid"] = float(np.median(ranks)) if ranks else 0.0
    metrics["correct_score_tied_target_count"] = int(
        sum(size > 1 for size in correct_score_tie_sizes)
    )
    metrics["correct_score_tie_size_mean"] = (
        float(np.mean(correct_score_tie_sizes)) if correct_score_tie_sizes else 0.0
    )
    metrics["correct_score_tie_size_max"] = (
        int(max(correct_score_tie_sizes)) if correct_score_tie_sizes else 0
    )
    logger.info("%s metrics: %s", label, metrics)
    return metrics
