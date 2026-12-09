"""Portable release checkpoints and explicit conversion from research checkpoints."""

from pathlib import Path
import torch
from .models import PrecursorGenerator, CompleteSetReranker


def build_model(stage, config, num_precursors=None):
    if stage == "generator":
        return PrecursorGenerator(
            num_precursors or config["num_precursors"],
            dropout=config.get("dropout", 0.12),
        )
    if stage != "reranker":
        raise ValueError(f"Unknown stage: {stage}")
    return CompleteSetReranker(
        dropout=config.get("dropout", 0.12),
        use_mixture_pool=config["mixture_pooling"],
        use_features=config.get("use_descriptors", True),
        use_prob_residual=config.get("probability_residual", True),
    )


def load(path, device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("format_version") != 1:
        raise ValueError(
            "Convert the research checkpoint with scripts/convert_checkpoint.py first."
        )
    model = build_model(ckpt["stage"], ckpt["config"])
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.to(device).eval(), ckpt


def save(path, model, stage, config, **metadata):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            format_version=1,
            stage=stage,
            config=config,
            state_dict={
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            },
            **metadata,
        ),
        path,
    )


def convert(source, destination, stage, dataset):
    # Conversion is explicitly for the authors' trusted local research artifacts.
    ckpt = torch.load(source, map_location="cpu", weights_only=False)
    args = ckpt["args"]
    state = ckpt["model_state_dict"]
    config = dict(dataset=dataset, dropout=args.get("dropout", 0.12))
    if args.get("dataset", dataset) != dataset:
        raise ValueError("Dataset/checkpoint mismatch")
    if stage == "generator":
        if (
            args.get("stage1_charge_mode") != "none"
            or args.get("hybrid_formula_encoder", False)
            or not args.get("separate_formula_encoders")
        ):
            raise ValueError(
                "Only final separate, composition-only generators are supported"
            )
        config["num_precursors"] = state["bias"].numel()
        removed_prefixes = ("charge_proj.", "charge_gate.", "charge_scale")
    else:
        if (
            not args.get("disable_slot_cross")
            or not args.get("disable_charge")
            or args.get("count_weight", 0) != 0
        ):
            raise ValueError("Unsupported experimental architecture")
        expected_mask = (
            "none"
            if dataset == "retro"
            else "only_base_plus_train_derived_plus_stoich_type_consistency"
        )
        if args.get("feature_ablation", "none") != expected_mask:
            raise ValueError(
                "Descriptor schema does not match the final dataset configuration"
            )
        config.update(
            mixture_pooling=not args.get("disable_mixture_pool", False),
            use_descriptors=not args.get("disable_features", False),
            probability_residual=not args.get("disable_prob_residual", False),
            num_slots=args.get("num_slots", 4),
        )
        removed_prefixes = (
            "charge_proj.",
            "charge_scale",
            "count_head.",
            "set_encoder.slot_cross_attn.",
        )
        if not config["mixture_pooling"]:
            removed_prefixes += ("set_encoder.pooling.",)
    filtered = {k: v for k, v in state.items() if not k.startswith(removed_prefixes)}
    if stage == "reranker":
        # The last 32 inputs were identically zero when charge was disabled.
        filtered["pair_proj.0.weight"] = filtered["pair_proj.0.weight"][
            :, :-32
        ].contiguous()
    model = build_model(stage, config)
    model.load_state_dict(filtered, strict=True)
    save(
        destination,
        model,
        stage,
        config,
        seed=args.get("seed"),
        selection_metric="validation precursor Top-20"
        if stage == "generator"
        else "validation conditional Combo@1 (chunk-512)",
    )
    return config
