"""Training entry points for the two learning tasks in RECIPE."""

from pathlib import Path
import logging
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from . import candidates as c
from .checkpoints import build_model, save
from .descriptors import mask_descriptors
from .evaluation import target_presence, evaluate
from .runtime import candidate_args, load_inputs, seed_all, write_json

log = logging.getLogger(__name__)


def train_generator(
    config, data_dir, output, device="cuda:0", seed=20260504, smoke=False
):
    seed_all(seed, deterministic=False)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    data, env, prior, _ = load_inputs(config["dataset"], data_dir, out / "cache")
    pack = c.precursor_tensors(data, None, 12, device)
    ds = c.RetrievalDataset(data["X_train"], data["y_train"], 12)
    if smoke:
        ds = Subset(ds, range(min(128, len(ds))))
    loader = DataLoader(ds, batch_size=config["generator_batch_size"], shuffle=True)
    model = build_model("generator", config, data["num_classes"]).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=1e-4
    )
    best = -1
    best_state = None
    for epoch in range(1 if smoke else config["generator_epochs"]):
        model.train()
        losses = []
        for elem, frac, mask, y in loader:
            logits = model(elem.to(device), frac.to(device), mask.to(device), *pack)
            loss = F.binary_cross_entropy_with_logits(logits, y.to(device).float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        x = data["X_val"][:32] if smoke else data["X_val"]
        y = data["y_val"][:32] if smoke else data["y_val"]
        p = c.predict_retriever(model, x, pack, device)
        metric = c.precursor_topk_metrics(y, p)["top_20"]
        log.info(
            "generator epoch=%s loss=%.6f val_top20=%.4f",
            epoch + 1,
            np.mean(losses),
            metric,
        )
        if metric > best:
            best = metric
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
    model.load_state_dict(best_state)
    saved_config = {**config, "num_precursors": data["num_classes"]}
    save(
        out / "generator.pt",
        model,
        "generator",
        saved_config,
        seed=seed,
        best_val_top20=best,
        smoke=smoke,
    )
    probs = {
        s: c.predict_retriever(model, data[f"X_{s}"], pack, device)
        for s in ["train", "val", "test"]
    }
    np.savez_compressed(out / "probabilities.npz", **probs)
    metrics = c.precursor_topk_metrics(data["y_test"], probs["test"])
    metrics.update(
        c.threshold_combo_metrics(
            data["y_test"],
            probs["test"],
            top_candidates=20 if config["dataset"] == "retro" else 15,
        )
    )
    write_json(out / "metrics.json", dict(seed=seed, smoke=smoke, metrics=metrics))


def train_reranker(
    config,
    data_dir,
    probs_path,
    output,
    device="cuda:0",
    seed=20260504,
    workers=8,
    smoke=False,
):
    seed_all(seed)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    data, env, prior, probs = load_inputs(
        config["dataset"], data_dir, out / "cache", probs_path
    )
    args = candidate_args(config, workers, seed)

    def inputs(split):
        n = 32 if smoke else len(data[f"X_{split}"])
        return data[f"X_{split}"][:n], data[f"y_{split}"][:n], probs[split][:n]

    arr = c.build_stage2_data(
        env, *inputs("train"), prior, data["precursor_X"], None, args
    )
    mask_descriptors(arr, config["dataset"])
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        c.FormulaListDataset(arr),
        batch_size=config["reranker_batch_size"],
        shuffle=True,
        drop_last=True,
        generator=g,
    )
    if not len(loader):
        raise ValueError("No complete training batches")
    val_cache, n = c.make_rank_cache(
        env, *inputs("val"), prior, data["precursor_X"], None, args, "val"
    )
    for sample in val_cache:
        mask_descriptors(sample, config["dataset"])
    model = build_model("reranker", config).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=1e-4
    )
    best = -1.0
    best_state = None
    for epoch in range(1 if smoke else config["reranker_epochs"]):
        model.train()
        losses = []
        for batch in loader:
            feats, te, tf, tm, ce, cf, cm, sizes, cc, labels = [
                x.to(device) for x in batch
            ]
            scores, cov = model(feats, te, tf, tm, ce, cf, cm, sizes, cc)
            lp = F.log_softmax(scores / config["temperature"], dim=-1)
            labels = labels.long()
            target = torch.full_like(
                lp, config["label_smoothing"] / (scores.shape[1] - 1)
            )
            target.scatter_(1, labels[:, None], 1 - config["label_smoothing"])
            rank_loss = -(target * lp).sum(-1).mean()
            pos = scores.gather(1, labels[:, None]).squeeze(1)
            negatives = (
                scores.masked_fill(F.one_hot(labels, scores.shape[1]).bool(), -1e9)
                .max(-1)
                .values
            )
            margin_loss = F.relu(config["margin"] + negatives - pos).mean()
            cov_pos = cov.gather(1, labels[:, None, None].expand(-1, 1, 118)).squeeze(1)
            cov_loss = F.binary_cross_entropy_with_logits(
                cov_pos, target_presence(te, tm)
            )
            loss = (
                rank_loss
                + config["margin_weight"] * margin_loss
                + config["coverage_weight"] * cov_loss
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        metrics = evaluate(model, val_cache, n, device, 512, "validation")
        score = metrics["combo_1_valid"]
        log.info(
            "reranker epoch=%s loss=%.6f val_conditional_c1=%.4f",
            epoch + 1,
            np.mean(losses),
            score,
        )
        if score > best:
            best = score
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
    model.load_state_dict(best_state)
    save(
        out / "reranker.pt",
        model,
        "reranker",
        config,
        seed=seed,
        best_val_conditional_c1=best,
        smoke=smoke,
    )
    write_json(
        out / "training.json",
        dict(seed=seed, smoke=smoke, best_val_conditional_c1=best, config=config),
    )
