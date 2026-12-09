from __future__ import annotations
import itertools, logging, random, time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from typing import Sequence
import numpy as np
import torch
from torch.utils.data import Dataset
from .env import VOLATILE_ELEMENTS
from .chemistry import extract_full_features

logger = logging.getLogger(__name__)
MAIN_KS = (1, 3, 5, 10, 20)
_TRAIN_STATE = {}
_CACHE_STATE = {}


def composition_to_sparse(comp_vec: np.ndarray, max_elems: int = 12, eps: float = 1e-6):
    comp = comp_vec / comp_vec.sum() if comp_vec.sum() > 0 else comp_vec
    idxs = np.where(comp > eps)[0]
    fracs = comp[idxs]
    order = np.argsort(-fracs)[:max_elems]
    return idxs[order] + 1, fracs[order]


def comp_to_sparse_arrays(comp: np.ndarray, max_elems: int = 12):
    elem, frac = composition_to_sparse(comp, max_elems=max_elems)
    elem_out = np.zeros(max_elems, dtype=np.int64)
    frac_out = np.zeros(max_elems, dtype=np.float32)
    mask_out = np.zeros(max_elems, dtype=bool)
    n = len(elem)
    if n:
        elem_out[:n] = elem
        frac_out[:n] = frac
        mask_out[:n] = True
    return elem_out, frac_out, mask_out


def dense_to_sparse_batch(X: np.ndarray, max_elems: int = 12):
    elems, fracs, masks = [], [], []
    for row in X:
        e, f, m = comp_to_sparse_arrays(row, max_elems=max_elems)
        elems.append(e)
        fracs.append(f)
        masks.append(m)
    return (
        np.asarray(elems, dtype=np.int64),
        np.asarray(fracs, dtype=np.float32),
        np.asarray(masks, dtype=bool),
    )


def set_to_composition_vec(pset: Sequence[int], precursor_x: np.ndarray) -> np.ndarray:
    if not pset:
        return np.zeros(precursor_x.shape[1], dtype=np.float32)
    return np.sum([precursor_x[p] for p in pset], axis=0).astype(np.float32)


def set_to_charge_vec(pset: Sequence[int], charge_x: np.ndarray | None) -> np.ndarray:
    if charge_x is None or not pset:
        return np.zeros(118, dtype=np.float32)
    return np.mean([charge_x[p] for p in pset], axis=0).astype(np.float32)


class RetrievalDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, max_elems=12):
        self.elem, self.frac, self.mask = dense_to_sparse_batch(X, max_elems)
        self.y = y.astype(np.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.elem[idx], self.frac[idx], self.mask[idx], self.y[idx]


class FormulaListDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data["feats"])

    def __getitem__(self, idx):
        return (
            self.data["feats"][idx],
            self.data["target_elem"][idx],
            self.data["target_frac"][idx],
            self.data["target_mask"][idx],
            self.data["cand_elem"][idx],
            self.data["cand_frac"][idx],
            self.data["cand_mask"][idx],
            self.data["sizes"][idx],
            self.data["cand_charge"][idx],
            np.int64(0),
        )


def make_candidate_arrays(combos, max_set_size=6):
    ids = np.zeros((len(combos), max_set_size), dtype=np.int64)
    mask = np.zeros((len(combos), max_set_size), dtype=bool)
    for i, combo in enumerate(combos):
        combo = list(combo)[:max_set_size]
        if combo:
            ids[i, : len(combo)] = combo
            mask[i, : len(combo)] = True
    return ids, mask


def combos_to_arrays(
    combos,
    probs,
    target_features,
    pke,
    pm,
    chem_prior,
    precursor_x,
    charge_x=None,
    max_elems=12,
):
    feats, elems, fracs, masks, sizes, charges = [], [], [], [], [], []
    for combo in combos:
        combo = list(combo)
        feats.append(
            extract_full_features(combo, probs, target_features, pke, pm, chem_prior)
        )
        comp = set_to_composition_vec(combo, precursor_x)
        elem, frac, mask = comp_to_sparse_arrays(comp, max_elems=max_elems)
        elems.append(elem)
        fracs.append(frac)
        masks.append(mask)
        sizes.append(len(combo))
        charges.append(set_to_charge_vec(combo, charge_x))
    return {
        "feats": np.asarray(feats, dtype=np.float32),
        "cand_elem": np.asarray(elems, dtype=np.int64),
        "cand_frac": np.asarray(fracs, dtype=np.float32),
        "cand_mask": np.asarray(masks, dtype=bool),
        "sizes": np.asarray(sizes, dtype=np.float32),
        "cand_charge": np.asarray(charges, dtype=np.float32),
    }


def precursor_tensors(data, charge_matrix, max_elems, device):
    e, f, m = dense_to_sparse_batch(data["precursor_X"], max_elems=max_elems)
    charge_tensor = None
    if charge_matrix is not None:
        charge_tensor = torch.as_tensor(
            charge_matrix, dtype=torch.float32, device=device
        )
    return (
        torch.as_tensor(e, device=device),
        torch.as_tensor(f, dtype=torch.float32, device=device),
        torch.as_tensor(m, dtype=torch.bool, device=device),
        charge_tensor,
    )


@torch.no_grad()
def predict_retriever(model, X, precursor_pack, device, max_elems=12, batch_size=256):
    model.eval()
    elems, fracs, masks = dense_to_sparse_batch(X, max_elems=max_elems)
    pe, pf, pm, pc = precursor_pack
    out = []
    for i in range(0, len(X), batch_size):
        te = torch.as_tensor(elems[i : i + batch_size], device=device)
        tf = torch.as_tensor(
            fracs[i : i + batch_size], dtype=torch.float32, device=device
        )
        tm = torch.as_tensor(masks[i : i + batch_size], dtype=torch.bool, device=device)
        logits = model(te, tf, tm, pe, pf, pm, pc)
        out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out, axis=0)


def precursor_topk_metrics(
    y, probs, topks=MAIN_KS, use_pred_threshold=False, pred_threshold=0.5
):
    """Top-k precursor coverage.

    By default this follows final_experiments with use_pred_threshold=False:
    the true precursor count is used as the minimum number of ranked labels to
    inspect, i.e. check_k = max(k, true_set_size). Threshold mode is retained
    only for legacy diagnostics.
    """
    metrics = {}
    valid = sum(1 for row in y if np.sum(row > 0) > 0)
    for k in topks:
        hit = 0
        for i in range(len(y)):
            true_ids = set(np.where(y[i] > 0)[0].tolist())
            if not true_ids:
                continue
            check_k = k
            if use_pred_threshold:
                pred_labels = np.where(probs[i] > pred_threshold)[0]
                if len(pred_labels) != len(true_ids):
                    continue
                check_k = max(k, len(pred_labels))
            else:
                check_k = max(k, len(true_ids))
            if true_ids.issubset(set(np.argsort(-probs[i])[:check_k].tolist())):
                hit += 1
        metrics[f"top_{k}"] = hit / max(len(y), 1) * 100
        metrics[f"top_{k}_valid"] = hit / max(valid, 1) * 100
    metrics["valid"] = valid
    metrics["full_denominator"] = len(y)
    metrics["use_pred_threshold"] = use_pred_threshold
    metrics["pred_threshold"] = pred_threshold
    return metrics


def threshold_combo_metrics(
    y, probs, topks=MAIN_KS, top_candidates=20, pred_threshold=0.5
):
    """Combo-k aligned with final_experiments calculate_combination_accuracy.

    The predicted set size is inferred from p > pred_threshold. If that size
    differs from the true set size, the sample misses every k. Candidate labels
    are the top `top_candidates` probabilities without chemistry filtering.
    Combinations of the inferred size are ranked by probability product.
    """
    max_k = max(topks)
    hits = {k: 0 for k in topks}
    rr_sum = 0.0
    ranks = []
    valid = 0
    scored = 0
    candidate_counts = []

    for i in range(len(y)):
        true_idx = np.where(y[i] > 0)[0]
        if len(true_idx) == 0:
            continue
        valid += 1
        true_set = tuple(sorted(true_idx.tolist()))
        pred_labels = np.where(probs[i] > pred_threshold)[0]
        if len(pred_labels) != len(true_set):
            continue
        combination_size = len(pred_labels)
        candidates = np.argsort(-probs[i])[: min(top_candidates, probs.shape[1])]
        if combination_size <= 0 or combination_size > len(candidates):
            continue

        combos = list(itertools.combinations(candidates.tolist(), combination_size))
        candidate_counts.append(len(combos))
        if not combos:
            continue
        normalized_combos = [tuple(sorted(combo)) for combo in combos]
        try:
            correct_idx = normalized_combos.index(true_set)
        except ValueError:
            continue
        product_values = np.asarray(
            [float(np.prod(probs[i, list(combo)])) for combo in combos],
            dtype=np.float64,
        )
        rank = int(np.sum(product_values > product_values[correct_idx]))
        scored += 1
        rank_1based = rank + 1
        ranks.append(rank_1based)
        rr_sum += 1.0 / rank_1based
        for k in topks:
            if rank < k:
                hits[k] += 1

    metrics = {}
    for k in topks:
        metrics[f"combo_{k}"] = hits[k] / max(len(y), 1) * 100
        metrics[f"combo_{k}_valid"] = hits[k] / max(valid, 1) * 100
        metrics[f"combo_{k}_scored"] = hits[k] / max(scored, 1) * 100
    metrics["mrr"] = rr_sum / max(len(y), 1)
    metrics["mrr_valid"] = rr_sum / max(valid, 1)
    metrics["mrr_scored"] = rr_sum / max(scored, 1)
    metrics["valid"] = valid
    metrics["scored"] = scored
    metrics["full_denominator"] = len(y)
    metrics["avg_candidates"] = (
        int(np.mean(candidate_counts)) if candidate_counts else 0
    )
    metrics["mean_rank_scored"] = float(np.mean(ranks)) if ranks else 0.0
    metrics["median_rank_scored"] = float(np.median(ranks)) if ranks else 0.0
    metrics["top_candidates"] = top_candidates
    metrics["pred_threshold"] = pred_threshold
    return metrics


def _init_train_worker(
    X,
    y,
    all_probs,
    pke,
    pm,
    chem_prior,
    precursor_x,
    charge_x,
    top_m,
    list_size,
    n_augment,
    max_elems,
    seed,
    hard_fraction,
    use_hard_metal_filter,
):
    global _TRAIN_STATE
    _TRAIN_STATE = locals()


def _build_train_sample(idx):
    s = _TRAIN_STATE
    X, y, all_probs = s["X"], s["y"], s["all_probs"]
    pke, pm, chem_prior = s["pke"], s["pm"], s["chem_prior"]
    precursor_x, charge_x = s["precursor_x"], s["charge_x"]
    top_m, list_size, n_augment = s["top_m"], s["list_size"], s["n_augment"]
    max_elems, hard_fraction = s["max_elems"], s["hard_fraction"]
    use_hard_metal_filter = s["use_hard_metal_filter"]
    rng = random.Random(int(s["seed"]) + idx * 9973)
    true_ids = set(np.where(y[idx] > 0)[0].tolist())
    if len(true_ids) < 2:
        return []
    target = X[idx]
    probs = all_probs[idx]
    order = np.argsort(-probs)
    raw_pool = order[:top_m].tolist()
    if use_hard_metal_filter:
        target_metals = set(np.where(target > 0)[0].tolist()) - VOLATILE_ELEMENTS
        pool = [p for p in raw_pool if pm[p].issubset(target_metals)]
        if len(pool) < 5:
            pool = raw_pool[:15]
    else:
        pool = raw_pool
    if len(pool) > 20:
        keep = [p for p in pool if p in true_ids]
        rest = [p for p in pool if p not in true_ids]
        pool = keep + rest[: 20 - len(keep)]
    true_list = sorted(true_ids)
    same_pool = [p for p in pool if p not in true_ids and probs[p] > 0]
    if not same_pool:
        same_pool = [p for p in pool if p not in true_ids][:10]
    if not same_pool:
        return []
    target_elem, target_frac, target_mask = comp_to_sparse_arrays(target, max_elems)
    out = []
    logp = np.log(np.clip(probs, 1e-9, 1.0))
    hard_negs = []
    hard_target = int(round((list_size - 1) * hard_fraction))
    if hard_target:
        scored = []
        hard_pool = pool[: min(len(pool), 12)]
        for sz in range(2, min(5, len(hard_pool)) + 1):
            for combo in itertools.combinations(hard_pool, sz):
                combo = tuple(sorted(combo))
                if set(combo) == true_ids:
                    continue
                scored.append((float(np.mean([logp[p] for p in combo])), combo))
        hard_negs = [
            c for _, c in sorted(scored, key=lambda x: x[0], reverse=True)[:hard_target]
        ]
    for aug in range(n_augment):
        seen = set(hard_negs)
        negs = list(hard_negs)
        for _ in range(list_size * 5):
            r = rng.random()
            if r < 0.45:
                sz = min(rng.randint(2, 5), len(pool))
                combo = tuple(sorted(rng.sample(pool, sz)))
            elif r < 0.8 and len(true_list) >= 2:
                combo = tuple(
                    sorted(
                        (true_ids - {rng.choice(true_list)}) | {rng.choice(same_pool)}
                    )
                )
            else:
                top_k = order[: min(12, len(order))].tolist()
                sz = min(rng.randint(2, 5), len(top_k))
                combo = tuple(sorted(rng.sample(top_k, sz)))
            if set(combo) == true_ids or combo in seen:
                continue
            seen.add(combo)
            negs.append(combo)
            if len(negs) >= list_size - 1:
                break
        if len(negs) < 5:
            continue
        while len(negs) < list_size - 1:
            negs.append(negs[rng.randint(0, len(negs) - 1)])
        combos = [true_list] + [list(c) for c in negs[: list_size - 1]]
        arr = combos_to_arrays(
            combos, probs, target, pke, pm, chem_prior, precursor_x, charge_x, max_elems
        )
        out.append(
            {
                "feats": arr["feats"],
                "target_elem": target_elem,
                "target_frac": target_frac,
                "target_mask": target_mask,
                "cand_elem": arr["cand_elem"],
                "cand_frac": arr["cand_frac"],
                "cand_mask": arr["cand_mask"],
                "sizes": arr["sizes"],
                "cand_charge": arr["cand_charge"],
            }
        )
    return out


def _build_train_chunk(indices):
    return [(idx, _build_train_sample(idx)) for idx in indices]


def _iter_chunks(n_items, chunk_size):
    chunk_size = max(int(chunk_size), 1)
    for start in range(0, n_items, chunk_size):
        yield list(range(start, min(start + chunk_size, n_items)))


def _bounded_chunk_results(executor, chunks, fn, max_in_flight):
    """Submit chunks lazily and yield results in the original chunk order."""
    chunk_iter = iter(chunks)
    futures = {}
    buffered = {}
    max_in_flight = max(int(max_in_flight), 1)
    next_submit = 0
    next_yield = 0

    def submit_next():
        nonlocal next_submit
        try:
            chunk = next(chunk_iter)
        except StopIteration:
            return False
        futures[executor.submit(fn, chunk)] = next_submit
        next_submit += 1
        return True

    for _ in range(max_in_flight):
        if not submit_next():
            break

    while futures:
        done, _ = wait(futures, return_when=FIRST_COMPLETED)
        for future in done:
            chunk_id = futures.pop(future)
            buffered[chunk_id] = future.result()
            submit_next()
        while next_yield in buffered:
            yield buffered.pop(next_yield)
            next_yield += 1


def build_stage2_data(env, X, y, probs, chem_prior, precursor_x, charge_x, args):
    pke, pm = env.precursor_key_elements, env.precursor_metals
    worker_args = (
        X,
        y,
        probs,
        pke,
        pm,
        chem_prior,
        precursor_x,
        charge_x,
        args.top_m,
        args.list_size,
        args.n_augment,
        args.max_elems,
        args.seed,
        args.hard_negative_fraction,
        getattr(args, "use_hard_metal_filter", True),
    )
    logger.info(
        "Build stage2 data workers=%d chunk=%d",
        args.num_workers,
        args.worker_chunk_size,
    )
    parts = {
        k: []
        for k in [
            "feats",
            "target_elem",
            "target_frac",
            "target_mask",
            "cand_elem",
            "cand_frac",
            "cand_mask",
            "sizes",
            "cand_charge",
        ]
    }
    t0 = time.time()
    if args.num_workers <= 0:
        _init_train_worker(*worker_args)
        result_iter = map(_build_train_sample, range(len(X)))
        for i, samples in enumerate(result_iter, 1):
            for sample in samples:
                for k in parts:
                    parts[k].append(sample[k])
            if i % 2000 == 0:
                logger.info(
                    "  stage2 data %d/%d samples=%d elapsed=%.0fs",
                    i,
                    len(X),
                    len(parts["feats"]),
                    time.time() - t0,
                )
    else:
        executor = ProcessPoolExecutor(
            max_workers=args.num_workers,
            initializer=_init_train_worker,
            initargs=worker_args,
        )
        chunks = _iter_chunks(len(X), args.worker_chunk_size)
        max_in_flight = max(1, args.num_workers * 4)
        try:
            logger.info("  bounded stage2 data inflight_chunks=%d", max_in_flight)
            done_items = 0
            for chunk_result in _bounded_chunk_results(
                executor, chunks, _build_train_chunk, max_in_flight
            ):
                for _, samples in chunk_result:
                    done_items += 1
                    for sample in samples:
                        for k in parts:
                            parts[k].append(sample[k])
                if done_items % 2000 == 0 or done_items == len(X):
                    logger.info(
                        "  stage2 data %d/%d samples=%d elapsed=%.0fs",
                        done_items,
                        len(X),
                        len(parts["feats"]),
                        time.time() - t0,
                    )
        finally:
            executor.shutdown(wait=True, cancel_futures=False)
    data = {
        "feats": np.stack(parts["feats"]).astype(np.float32),
        "target_elem": np.stack(parts["target_elem"]).astype(np.int64),
        "target_frac": np.stack(parts["target_frac"]).astype(np.float32),
        "target_mask": np.stack(parts["target_mask"]).astype(bool),
        "cand_elem": np.stack(parts["cand_elem"]).astype(np.int64),
        "cand_frac": np.stack(parts["cand_frac"]).astype(np.float32),
        "cand_mask": np.stack(parts["cand_mask"]).astype(bool),
        "sizes": np.stack(parts["sizes"]).astype(np.float32),
        "cand_charge": np.stack(parts["cand_charge"]).astype(np.float32),
    }
    logger.info(
        "Stage2 data: %s feature_mem=%.1fGB",
        data["feats"].shape,
        data["feats"].nbytes / 1e9,
    )
    return data


def _init_cache_worker(
    X,
    y,
    probs,
    pke,
    pm,
    chem_prior,
    precursor_x,
    charge_x,
    top_m,
    max_elems,
    eval_pool_cap,
    eval_keep_gt_for_cap,
    use_pred_threshold_metrics,
    pred_threshold,
    use_hard_metal_filter,
    eval_min_set_size,
    eval_max_set_size,
):
    global _CACHE_STATE
    _CACHE_STATE = locals()


def _build_cache_sample(idx):
    s = _CACHE_STATE
    X, y, probs = s["X"], s["y"], s["probs"]
    pke, pm, chem_prior = s["pke"], s["pm"], s["chem_prior"]
    precursor_x, charge_x = s["precursor_x"], s["charge_x"]
    top_m, max_elems = s["top_m"], s["max_elems"]
    eval_pool_cap = s["eval_pool_cap"]
    eval_keep_gt_for_cap = s["eval_keep_gt_for_cap"]
    use_pred_threshold_metrics = s["use_pred_threshold_metrics"]
    pred_threshold = s["pred_threshold"]
    use_hard_metal_filter = s["use_hard_metal_filter"]
    eval_min_set_size = s["eval_min_set_size"]
    eval_max_set_size = s["eval_max_set_size"]
    true_ids = set(np.where(y[idx] > 0)[0].tolist())
    if len(true_ids) == 0:
        return {"valid": 0, "sample": None, "oracle": 0, "n": 0}
    target = X[idx]
    row_probs = probs[idx]
    raw_pool = np.argsort(-row_probs)[:top_m].tolist()
    if use_hard_metal_filter:
        target_metals = set(np.where(target > 0)[0].tolist()) - VOLATILE_ELEMENTS
        pool = [p for p in raw_pool if pm[p].issubset(target_metals)]
        if len(pool) < 2:
            pool = raw_pool[:10]
    else:
        pool = raw_pool
    if eval_pool_cap > 0 and len(pool) > eval_pool_cap:
        pool = pool[:eval_pool_cap]
    combos = []
    for sz in range(eval_min_set_size, min(eval_max_set_size, len(pool)) + 1):
        combos.extend(list(c) for c in itertools.combinations(pool, sz))
    correct_idx = None
    for ci, combo in enumerate(combos):
        if set(combo) == true_ids:
            correct_idx = ci
            break
    if not combos:
        return {
            "valid": 1,
            "sample": None,
            "oracle": int(true_ids.issubset(set(pool))),
            "n": 0,
        }
    arr = combos_to_arrays(
        combos, row_probs, target, pke, pm, chem_prior, precursor_x, charge_x, max_elems
    )
    combo_log_scores = np.asarray(
        [
            float(
                np.sum(
                    np.log(
                        np.asarray(
                            [row_probs[p] for p in combo], dtype=np.float64
                        ).clip(min=1e-300)
                    )
                )
            )
            for combo in combos
        ],
        dtype=np.float64,
    )
    product_scores = np.exp(combo_log_scores).astype(np.float32)
    te, tf, tm = comp_to_sparse_arrays(target, max_elems)
    return {
        "valid": 1,
        "oracle": int(true_ids.issubset(set(pool))),
        "n": len(combos),
        "sample": {
            "target_idx": idx,
            "correct_idx": correct_idx,
            "gt_ids": sorted(true_ids),
            "pool_ids": [int(p) for p in pool],
            "pool_probs": [float(row_probs[p]) for p in pool],
            "combos": [list(c) for c in combos],
            "product_scores": product_scores,
            "sum_log_scores": combo_log_scores,
            "target_elem": te,
            "target_frac": tf,
            "target_mask": tm,
            **arr,
        },
    }


def _build_cache_chunk(indices):
    return [(idx, _build_cache_sample(idx)) for idx in indices]


def make_rank_cache(env, X, y, probs, chem_prior, precursor_x, charge_x, args, split):
    pke, pm = env.precursor_key_elements, env.precursor_metals
    worker_args = (
        X,
        y,
        probs,
        pke,
        pm,
        chem_prior,
        precursor_x,
        charge_x,
        args.top_m,
        args.max_elems,
        args.eval_pool_cap,
        False,
        getattr(args, "use_pred_threshold_metrics", False),
        getattr(args, "pred_threshold", 0.5),
        getattr(args, "use_hard_metal_filter", True),
        getattr(args, "eval_min_set_size", 2),
        getattr(args, "eval_max_set_size", 5),
    )
    cache, valid, oracle, total = [], 0, 0, 0
    t0 = time.time()
    if args.num_workers <= 0:
        _init_cache_worker(*worker_args)
        for i, idx in enumerate(range(len(X)), 1):
            r = _build_cache_sample(idx)
            valid += r["valid"]
            oracle += r["oracle"]
            total += r["n"]
            if r["sample"] is not None:
                cache.append(r["sample"])
            if i % 300 == 0:
                logger.info(
                    "  %s cache %d/%d oracle=%.1f%% avg=%d elapsed=%.0fs",
                    split,
                    i,
                    len(X),
                    oracle / max(valid, 1) * 100,
                    total // max(len(cache), 1),
                    time.time() - t0,
                )
    else:
        executor = ProcessPoolExecutor(
            max_workers=args.num_workers,
            initializer=_init_cache_worker,
            initargs=worker_args,
        )
        try:
            chunk_size = max(1, args.worker_chunk_size)
            chunks = _iter_chunks(len(X), chunk_size)
            max_in_flight = max(1, args.num_workers * 4)
            logger.info("  bounded %s cache inflight_chunks=%d", split, max_in_flight)
            for i, chunk_result in enumerate(
                _bounded_chunk_results(
                    executor, chunks, _build_cache_chunk, max_in_flight
                ),
                1,
            ):
                for _, r in chunk_result:
                    valid += r["valid"]
                    oracle += r["oracle"]
                    total += r["n"]
                    if r["sample"] is not None:
                        cache.append(r["sample"])
                done_items = min(i * chunk_size, len(X))
                if done_items % 300 == 0 or done_items == len(X):
                    logger.info(
                        "  %s cache %d/%d oracle=%.1f%% avg=%d elapsed=%.0fs",
                        split,
                        done_items,
                        len(X),
                        oracle / max(valid, 1) * 100,
                        total // max(len(cache), 1),
                        time.time() - t0,
                    )
        finally:
            executor.shutdown(wait=True, cancel_futures=False)
    logger.info(
        "%s cache: samples=%d valid=%d Oracle@%d=%.2f%% (%d/%d) total=%d avg=%d elapsed=%.0fs",
        split,
        len(cache),
        valid,
        args.top_m,
        oracle / max(valid, 1) * 100,
        oracle,
        valid,
        total,
        total // max(len(cache), 1),
        time.time() - t0,
    )
    return cache, valid
