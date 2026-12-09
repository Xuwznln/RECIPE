"""Command-line interface: train, evaluate, export probabilities, and predict."""

from pathlib import Path
import argparse, itertools, json, logging
import numpy as np
import torch
from . import candidates as c
from .checkpoints import load
from .data import extract_element_composition_features
from .descriptors import mask_descriptors
from .env import VOLATILE_ELEMENTS
from .evaluation import evaluate, score_sample
from .runtime import candidate_args, load_inputs, seed_all, write_json


def main():
    p = argparse.ArgumentParser(prog="recipe")
    sub = p.add_subparsers(dest="command", required=True)
    for command in [
        "train-generator",
        "train-reranker",
        "evaluate",
        "export-probabilities",
        "evaluate-generator",
        "predict",
    ]:
        q = sub.add_parser(command)
        q.add_argument("--config", required=True, type=Path)
        q.add_argument("--data-dir", type=Path, default=Path("data"))
        q.add_argument("--output", type=Path, required=True)
        q.add_argument("--device", default="cuda:0")
        q.add_argument("--workers", type=int, default=8)
        if command.startswith("train"):
            q.add_argument("--seed", type=int, default=20260504)
            q.add_argument("--smoke", action="store_true")
        if command in ["train-reranker", "evaluate", "evaluate-generator"]:
            q.add_argument("--probabilities", type=Path, required=True)
        if command in ["evaluate", "export-probabilities"]:
            q.add_argument(
                "--checkpoint",
                type=Path,
                nargs="+" if command == "evaluate" else None,
                required=True,
            )
        if command == "evaluate-generator":
            q.add_argument("--filter-probabilities", action="store_true")
        if command == "evaluate":
            q.add_argument("--chunk-size", type=int, default=8192)
            q.add_argument(
                "--limit",
                type=int,
                default=0,
                help="Debug subset; never report as full benchmark",
            )
        if command == "predict":
            q.add_argument("--generator", type=Path, required=True)
            q.add_argument("--reranker", type=Path, required=True)
            q.add_argument("--target", required=True)
            q.add_argument("--top-k", type=int, default=20)
    args = p.parse_args()
    if (
        getattr(args, "limit", 0) < 0
        or getattr(args, "top_k", 1) < 1
        or args.workers < 0
    ):
        p.error("limit/workers must be nonnegative and top-k must be positive")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    torch.set_num_threads(4)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA is unavailable; pass --device cpu explicitly")
    config = json.loads(args.config.read_text())
    dataset = config["dataset"]
    if "filter_probabilities" in config and type(config["filter_probabilities"]) is not bool:
        p.error("filter_probabilities must be a JSON boolean")
    if "filter_probabilities" in config and args.command not in (
        "export-probabilities", "evaluate-generator"
    ):
        p.error("This generator control is for export-probabilities or evaluate-generator")
    if args.command.startswith("train"):
        from .training import train_generator, train_reranker

        if args.command == "train-generator":
            return train_generator(
                config, args.data_dir, args.output, args.device, args.seed, args.smoke
            )
        return train_reranker(
            config,
            args.data_dir,
            args.probabilities,
            args.output,
            args.device,
            args.seed,
            args.workers,
            args.smoke,
        )
    seed_all(20260504)
    data, env, prior, probs = load_inputs(
        dataset,
        args.data_dir,
        args.output.parent / "cache",
        getattr(args, "probabilities", None),
    )
    if args.command == "evaluate-generator":
        probabilities = probs["test"].copy()
        filtered = args.filter_probabilities or config.get("filter_probabilities", False)
        if filtered:
            for i, x in enumerate(data["X_test"]):
                metals = set(np.flatnonzero(x > 0)) - VOLATILE_ELEMENTS
                invalid = [
                    j
                    for j, elements in enumerate(env.precursor_metals)
                    if not elements.issubset(metals)
                ]
                probabilities[i, invalid] = 0
        metrics = c.precursor_topk_metrics(data["y_test"], probabilities)
        ranks = np.argsort(np.argsort(-probabilities, axis=1), axis=1) + 1
        labels = data["y_test"] > 0
        metrics["precursor_mrr"] = float(np.mean(1.0 / ranks[labels]))
        metrics.update(
            c.threshold_combo_metrics(
                data["y_test"],
                probabilities,
                top_candidates=20 if dataset == "retro" else 15,
            )
        )
        write_json(
            args.output,
            dict(
                dataset=dataset,
                compatibility_filter=filtered,
                metrics=metrics,
            ),
        )
        return
    if args.command == "export-probabilities":
        model, ck = load(args.checkpoint, args.device)
        if ck["stage"] != "generator" or ck["config"]["dataset"] != dataset:
            raise ValueError("Wrong checkpoint")
        pack = c.precursor_tensors(data, None, 12, args.device)
        arrays = {
            s: c.predict_retriever(model, data[f"X_{s}"], pack, args.device)
            for s in ["train", "val", "test"]
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output, **arrays)
        return
    if args.command == "evaluate":
        if args.chunk_size <= 0:
            p.error("--chunk-size must be positive")
        n = args.limit or len(data["X_test"])
        n = min(n, len(data["X_test"]))
        cache, full_n = c.make_rank_cache(
            env,
            data["X_test"][:n],
            data["y_test"][:n],
            probs["test"][:n],
            prior,
            data["precursor_X"],
            None,
            candidate_args(config, args.workers),
            "test",
        )
        for sample in cache:
            mask_descriptors(sample, dataset)
        rows = []
        for path in args.checkpoint:
            model, ck = load(path, args.device)
            if ck["stage"] != "reranker" or ck["config"]["dataset"] != dataset:
                raise ValueError("Wrong checkpoint")
            metrics = evaluate(model, cache, full_n, args.device, args.chunk_size)
            rows.append(
                dict(checkpoint=path.name, seed=ck.get("seed"), metrics=metrics)
            )
            del model
        keys = [
            "combo_1_full",
            "combo_3_full",
            "combo_5_full",
            "combo_10_full",
            "combo_20_full",
            "combo_mrr_full",
        ]
        aggregate = {
            k: dict(
                mean=float(np.mean([r["metrics"][k] for r in rows])),
                sample_sd=float(np.std([r["metrics"][k] for r in rows], ddof=1))
                if len(rows) > 1
                else None,
            )
            for k in keys
        }
        write_json(
            args.output,
            dict(
                dataset=dataset,
                subset=bool(args.limit),
                chunk_size=args.chunk_size,
                n_targets=full_n,
                runs=rows,
                aggregate=aggregate,
            ),
        )
        return
    generator, gck = load(args.generator, args.device)
    reranker, rck = load(args.reranker, args.device)
    if (
        gck["stage"] != "generator"
        or rck["stage"] != "reranker"
        or any(ck["config"]["dataset"] != dataset for ck in [gck, rck])
    ):
        raise ValueError("Wrong checkpoint")
    from pymatgen.core import Composition

    Composition(
        args.target
    )  # Reject malformed user input rather than silently using zeros.
    x = extract_element_composition_features([args.target])[0]
    pack = c.precursor_tensors(data, None, 12, args.device)
    probabilities = c.predict_retriever(generator, x[None], pack, args.device)[0]
    raw = np.argsort(-probabilities)[: config["top_m"]].tolist()
    metals = set(np.where(x > 0)[0].tolist()) - VOLATILE_ELEMENTS
    pool = (
        [pid for pid in raw if env.precursor_metals[pid].issubset(metals)]
        if config["compatibility_filter"]
        else raw
    )
    if len(pool) < 2:
        pool = raw[:10]
    pool = pool[: config["pool_cap"]]
    combos = [
        list(v)
        for size in range(
            config["min_set_size"], min(config["max_set_size"], len(pool)) + 1
        )
        for v in itertools.combinations(pool, size)
    ]
    if not combos:
        raise ValueError("No candidate sets for this target")
    sample = c.combos_to_arrays(
        combos,
        probabilities,
        x,
        env.precursor_key_elements,
        env.precursor_metals,
        prior,
        data["precursor_X"],
    )
    sample["target_elem"], sample["target_frac"], sample["target_mask"] = (
        c.comp_to_sparse_arrays(x)
    )
    mask_descriptors(sample, dataset)
    with torch.no_grad():
        scores = score_sample(reranker, sample, args.device, chunk=len(combos))
    mapping = data["precursor_id_mapping"]
    top = np.argsort(-scores, kind="stable")[: args.top_k]
    write_json(
        args.output,
        dict(
            target=args.target,
            n_candidates=len(combos),
            predictions=[
                dict(
                    rank=j + 1,
                    precursors=[mapping[str(pid)][0] for pid in combos[i]],
                    score=float(scores[i]),
                )
                for j, i in enumerate(top)
            ],
        ),
    )


if __name__ == "__main__":
    main()
