"""RECIPE formula encoders and complete-set reranker."""

from __future__ import annotations
import warnings
import numpy as np
import torch
from torch import nn

NUM_ELEMENTS = 118
PHYSICAL_FEATURE_IDXS = [0, 1, 2, 3]
VALENCE_FEATURE_IDXS = [4, 5, 6, 7, 8, 9]
TOTAL_FEAT_DIM = 374


def build_element_phys_table() -> np.ndarray:
    """Build a physical/valence table without depending on CrabNet code."""
    warnings.filterwarnings("ignore", message="No Pauling electronegativity")
    table = np.zeros((NUM_ELEMENTS + 1, 10), dtype=np.float32)
    try:
        from pymatgen.core import Element
    except Exception:
        for z in range(1, NUM_ELEMENTS + 1):
            table[z, 0] = z / 118.0
        return table

    xs, rs, masses = [], [], []
    for z in range(1, NUM_ELEMENTS + 1):
        try:
            e = Element.from_Z(z)
            if e.X is not None and not (isinstance(e.X, float) and np.isnan(e.X)):
                xs.append(float(e.X))
            if e.atomic_radius is not None:
                rs.append(float(e.atomic_radius))
            if e.atomic_mass is not None:
                masses.append(float(e.atomic_mass))
        except Exception:
            pass
    x_mean = float(np.mean(xs)) if xs else 1.8
    r_mean = float(np.mean(rs)) if rs else 1.5
    m_mean = float(np.mean(masses)) if masses else 100.0

    for z in range(1, NUM_ELEMENTS + 1):
        try:
            e = Element.from_Z(z)
            x = (
                float(e.X)
                if e.X is not None and not (isinstance(e.X, float) and np.isnan(e.X))
                else x_mean
            )
            radius = float(e.atomic_radius) if e.atomic_radius is not None else r_mean
            mass = float(e.atomic_mass) if e.atomic_mass is not None else m_mean
            group = int(e.group) if e.group is not None else 0
            row = int(e.row) if e.row is not None else 0
            try:
                valence = int(e.valence[1]) if e.valence is not None else 0
            except Exception:
                valence = 0
            table[z] = [
                z / 118.0,
                x / 4.0,
                radius / 3.0,
                mass / 300.0,
                group / 18.0,
                row / 9.0,
                valence / 8.0,
                float(e.is_metal),
                float(e.is_transition_metal),
                float(e.is_alkali or e.is_alkaline),
            ]
        except Exception:
            table[z] = [
                z / 118.0,
                x_mean / 4.0,
                r_mean / 3.0,
                m_mean / 300.0,
                0,
                0,
                0,
                0,
                0,
                0,
            ]
    return table


class FormulaTransformerEncoder(nn.Module):
    """Local formula-token Transformer block, inspired by but not using CrabNet.

    The 10-d element table is split into physical properties
    (Z/electronegativity/radius/mass) and valence/periodic/type features
    (group/row/valence/metal flags) for ablation.
    """

    def __init__(
        self,
        d_emb=32,
        d_model=96,
        num_heads=4,
        num_layers=2,
        dropout=0.1,
        use_element_embedding=True,
        use_phys_features=True,
        use_physical_features=None,
        use_valence_features=None,
        use_fraction=True,
        use_self_attention=True,
    ):
        super().__init__()
        self.elem_emb = nn.Embedding(NUM_ELEMENTS + 1, d_emb, padding_idx=0)
        self.register_buffer(
            "phys_table", torch.tensor(build_element_phys_table(), dtype=torch.float32)
        )
        self.use_element_embedding = use_element_embedding
        self.use_phys_features = use_phys_features
        if use_physical_features is None:
            use_physical_features = use_phys_features
        if use_valence_features is None:
            use_valence_features = use_phys_features
        self.use_physical_features = use_physical_features
        self.use_valence_features = use_valence_features
        feature_mask = torch.zeros(10, dtype=torch.float32)
        if use_physical_features:
            feature_mask[PHYSICAL_FEATURE_IDXS] = 1.0
        if use_valence_features:
            feature_mask[VALENCE_FEATURE_IDXS] = 1.0
        self.register_buffer("phys_feature_mask", feature_mask.view(1, 1, -1))
        self.use_fraction = use_fraction
        self.use_self_attention = use_self_attention
        self.input_proj = nn.Sequential(
            nn.Linear(d_emb + 10 + 1, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self, elem_idx: torch.Tensor, fracs: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        elem_part = self.elem_emb(elem_idx.long())
        if not self.use_element_embedding:
            elem_part = torch.zeros_like(elem_part)
        phys_part = self.phys_table[elem_idx.long()]
        phys_part = phys_part * self.phys_feature_mask.to(phys_part.dtype)
        frac_part = fracs.float().unsqueeze(-1)
        if not self.use_fraction:
            frac_part = torch.zeros_like(frac_part)
        tok = torch.cat([elem_part, phys_part, frac_part], dim=-1)
        h = self.input_proj(tok)
        if not self.use_self_attention:
            weights = mask.float().unsqueeze(-1)
            pooled = (h * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
            return self.out_norm(pooled)
        cls = self.cls.expand(h.size(0), -1, -1)
        h = torch.cat([cls, h], dim=1)
        key_pad = torch.cat(
            [
                torch.zeros(h.size(0), 1, dtype=torch.bool, device=h.device),
                ~mask.bool(),
            ],
            dim=1,
        )
        h = self.encoder(h, src_key_padding_mask=key_pad)
        return self.out_norm(h[:, 0])


class PrecursorGenerator(nn.Module):
    """Separate target/precursor formula encoders with gated compatibility scores."""

    def __init__(self, num_precursors, d_formula=96, d_model=192, dropout=0.12):
        super().__init__()
        kw = dict(d_model=d_formula, dropout=dropout, use_phys_features=False)
        self.target_encoder = FormulaTransformerEncoder(**kw)
        self.precursor_encoder = FormulaTransformerEncoder(**kw)
        self.target_proj = nn.Sequential(
            nn.Linear(d_formula, d_model), nn.LayerNorm(d_model), nn.GELU()
        )
        self.precursor_proj = nn.Sequential(
            nn.Linear(d_formula, d_model), nn.LayerNorm(d_model), nn.GELU()
        )
        self.scale = nn.Parameter(torch.tensor(d_model**-0.5))
        self.bias = nn.Parameter(torch.zeros(num_precursors))
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, 1)
        )

    def encode_target(self, elem, frac, mask):
        return self.target_proj(self.target_encoder(elem, frac, mask))

    def encode_precursors(self, elem, frac, mask, charge=None):
        return self.precursor_proj(self.precursor_encoder(elem, frac, mask))

    def logits_from_memory(self, target_emb, precursor_memory):
        dot = torch.matmul(target_emb, precursor_memory.t()) * self.scale
        target_rep = target_emb.unsqueeze(1).expand(-1, precursor_memory.size(0), -1)
        precursor_rep = precursor_memory.unsqueeze(0).expand(target_emb.size(0), -1, -1)
        return (
            dot
            + self.gate(torch.cat([target_rep, precursor_rep], dim=-1)).squeeze(-1)
            + self.bias
        )

    def forward(
        self,
        target_elem,
        target_frac,
        target_mask,
        precursor_elem,
        precursor_frac,
        precursor_mask,
        charge=None,
    ):
        return self.logits_from_memory(
            self.encode_target(target_elem, target_frac, target_mask),
            self.encode_precursors(precursor_elem, precursor_frac, precursor_mask),
        )


class MixtureOfPooling(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.attn_pool = nn.Linear(d_model, 1)
        self.target_query = nn.Linear(d_model, d_model)
        self.gate = nn.Sequential(
            nn.Linear(d_model * 5, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 5),
        )

    def forward(self, tokens, mask, target_emb, slot_states):
        mask_f = mask.float().unsqueeze(-1)
        mean_pool = (tokens * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        max_pool = tokens.masked_fill(~mask.unsqueeze(-1), -1e9).max(dim=1).values

        attn = self.attn_pool(tokens).squeeze(-1).masked_fill(~mask, -1e9)
        attn_pool = (tokens * torch.softmax(attn, dim=-1).unsqueeze(-1)).sum(dim=1)

        tq = self.target_query(target_emb).unsqueeze(1)
        target_scores = (tokens * tq).sum(dim=-1) / (tokens.size(-1) ** 0.5)
        target_scores = target_scores.masked_fill(~mask, -1e9)
        target_pool = (tokens * torch.softmax(target_scores, dim=-1).unsqueeze(-1)).sum(
            dim=1
        )

        slot_pool = slot_states.mean(dim=1)
        all_pools = torch.stack(
            [mean_pool, max_pool, attn_pool, target_pool, slot_pool], dim=1
        )
        gate_in = torch.cat(
            [mean_pool, max_pool, attn_pool, target_pool, slot_pool], dim=-1
        )
        weights = torch.softmax(self.gate(gate_in), dim=-1).unsqueeze(-1)
        return (all_pools * weights).sum(dim=1), weights.squeeze(-1)


class TargetSetEncoder(nn.Module):
    def __init__(
        self,
        d_formula=64,
        num_heads=4,
        num_slots=4,
        dropout=0.15,
        use_mixture_pool=True,
    ):
        super().__init__()
        self.token_encoder = FormulaTransformerEncoder(
            d_model=d_formula,
            num_heads=num_heads,
            num_layers=2,
            dropout=dropout,
        )
        self.num_slots = num_slots
        self.use_mixture_pool = use_mixture_pool
        self.reaction_slots = nn.Parameter(torch.randn(num_slots, d_formula) * 0.02)
        self.target_to_slot = nn.Sequential(
            nn.Linear(d_formula, d_formula),
            nn.LayerNorm(d_formula),
            nn.GELU(),
        )
        self.slot_norm = nn.LayerNorm(d_formula)
        self.slot_ffn = nn.Sequential(
            nn.Linear(d_formula, d_formula * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_formula * 2, d_formula),
        )
        self.pooling = (
            MixtureOfPooling(d_formula, dropout=dropout) if use_mixture_pool else None
        )

    def encode_tokens(self, elem, frac, mask):
        tok = torch.cat(
            [
                self.token_encoder.elem_emb(elem.long()),
                self.token_encoder.phys_table[elem.long()],
                frac.float().unsqueeze(-1),
            ],
            dim=-1,
        )
        h = self.token_encoder.input_proj(tok)
        cls = self.token_encoder.cls.expand(h.size(0), -1, -1)
        h = torch.cat([cls, h], dim=1)
        key_pad = torch.cat(
            [
                torch.zeros(h.size(0), 1, dtype=torch.bool, device=h.device),
                ~mask.bool(),
            ],
            dim=1,
        )
        h = self.token_encoder.encoder(h, src_key_padding_mask=key_pad)
        valid_mask = torch.cat(
            [
                torch.ones(h.size(0), 1, dtype=torch.bool, device=h.device),
                mask.bool(),
            ],
            dim=1,
        )
        return self.token_encoder.out_norm(h), valid_mask

    def forward(
        self, target_elem, target_frac, target_mask, cand_elem, cand_frac, cand_mask
    ):
        target_tokens, target_valid = self.encode_tokens(
            target_elem.long(), target_frac.float(), target_mask.bool()
        )
        target_emb = target_tokens[:, 0]

        cand_tokens, cand_valid = self.encode_tokens(
            cand_elem.long(), cand_frac.float(), cand_mask.bool()
        )
        slot_seed = self.reaction_slots.unsqueeze(0).expand(cand_tokens.size(0), -1, -1)
        target_cond = self.target_to_slot(target_emb).unsqueeze(1)
        slots = slot_seed + target_cond
        slots = self.slot_norm(slots)
        slots = self.slot_norm(slots + self.slot_ffn(slots))
        if self.use_mixture_pool:
            set_emb, pool_weights = self.pooling(
                cand_tokens, cand_valid, target_emb, slots
            )
        else:
            set_emb = slots.mean(dim=1)
            pool_weights = torch.zeros(
                cand_tokens.size(0), 5, device=cand_tokens.device
            )
            pool_weights[:, -1] = 1.0
        return {
            "target_emb": target_emb,
            "target_tokens": target_tokens,
            "target_valid": target_valid,
            "set_emb": set_emb,
            "slot_states": slots,
            "pool_weights": pool_weights,
        }


class CompleteSetReranker(nn.Module):
    def __init__(
        self,
        feat_dim=TOTAL_FEAT_DIM,
        d_formula=64,
        d_token=192,
        num_heads=4,
        num_layers=2,
        dropout=0.15,
        num_slots=4,
        use_mixture_pool=True,
        use_features=True,
        use_prob_residual=True,
        prob_residual_init=0.05,
        freeze_prob_residual=False,
        feature_mask=None,
    ):
        super().__init__()
        self.set_encoder = TargetSetEncoder(
            d_formula=d_formula,
            num_heads=num_heads,
            num_slots=num_slots,
            dropout=dropout,
            use_mixture_pool=use_mixture_pool,
        )
        self.use_mixture_pool = use_mixture_pool
        self.use_features = use_features
        self.use_prob_residual = use_prob_residual
        mask_tensor = (
            None
            if feature_mask is None
            else torch.as_tensor(feature_mask, dtype=torch.float32).view(1, 1, -1)
        )
        self.register_buffer(
            "descriptor_feature_mask",
            mask_tensor,
            persistent=False,
        )
        self.feature_proj = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.size_proj = nn.Sequential(nn.Linear(1, 16), nn.GELU(), nn.Linear(16, 16))
        self.coverage_head = nn.Sequential(
            nn.LayerNorm(d_formula),
            nn.Linear(d_formula, d_formula),
            nn.GELU(),
            nn.Linear(d_formula, 118),
        )
        pair_dim = 128 + d_formula * 4 + 16
        self.pair_proj = nn.Sequential(
            nn.Linear(pair_dim, d_token),
            nn.LayerNorm(d_token),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=num_heads,
            dim_feedforward=d_token * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.list_encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.score_head = nn.Sequential(
            nn.LayerNorm(d_token),
            nn.Linear(d_token, d_token // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_token // 2, 1),
        )
        self.prob_residual = nn.Parameter(
            torch.tensor(float(prob_residual_init)),
            requires_grad=not freeze_prob_residual,
        )

    def forward(
        self,
        feats,
        target_elem,
        target_frac,
        target_mask,
        cand_elem,
        cand_frac,
        cand_mask,
        sizes,
        cand_charge=None,
    ):
        if feats.dim() == 2:
            feats = feats.unsqueeze(0)
            cand_elem = cand_elem.unsqueeze(0)
            cand_frac = cand_frac.unsqueeze(0)
            cand_mask = cand_mask.unsqueeze(0)
            sizes = sizes.unsqueeze(0)
            if cand_charge is not None:
                cand_charge = cand_charge.unsqueeze(0)
        if target_elem.dim() == 1:
            target_elem = target_elem.unsqueeze(0)
            target_frac = target_frac.unsqueeze(0)
            target_mask = target_mask.unsqueeze(0)

        bsz, list_len, _ = feats.shape
        flat_elem = cand_elem.reshape(bsz * list_len, -1)
        flat_frac = cand_frac.reshape(bsz * list_len, -1)
        flat_mask = cand_mask.reshape(bsz * list_len, -1)
        target_elem_flat = (
            target_elem.unsqueeze(1)
            .expand(-1, list_len, -1)
            .reshape(bsz * list_len, -1)
        )
        target_frac_flat = (
            target_frac.unsqueeze(1)
            .expand(-1, list_len, -1)
            .reshape(bsz * list_len, -1)
        )
        target_mask_flat = (
            target_mask.unsqueeze(1)
            .expand(-1, list_len, -1)
            .reshape(bsz * list_len, -1)
        )

        enc = self.set_encoder(
            target_elem_flat,
            target_frac_flat,
            target_mask_flat,
            flat_elem,
            flat_frac,
            flat_mask,
        )
        target_emb = enc["target_emb"].view(bsz, list_len, -1)
        set_emb = enc["set_emb"].view(bsz, list_len, -1)
        slot_states = enc["slot_states"].view(
            bsz, list_len, enc["slot_states"].size(1), -1
        )

        descriptor_feats = feats.float()
        if self.descriptor_feature_mask is not None:
            descriptor_feats = descriptor_feats * self.descriptor_feature_mask
        if self.use_features:
            feat_emb = self.feature_proj(descriptor_feats)
        else:
            feat_emb = torch.zeros(bsz, list_len, 128, device=feats.device)
        size_emb = self.size_proj((sizes.float() / 8.0).unsqueeze(-1))
        pair = torch.cat(
            [
                feat_emb,
                target_emb,
                set_emb,
                torch.abs(target_emb - set_emb),
                target_emb * set_emb,
                size_emb,
            ],
            dim=-1,
        )
        tokens = self.list_encoder(self.pair_proj(pair))
        scores = self.score_head(tokens).squeeze(-1)
        if self.use_prob_residual:
            base_prob = feats[..., 0].clamp(min=1e-8)
            scores = scores + self.prob_residual * torch.log(base_prob)
        coverage_logits = self.coverage_head(slot_states.mean(dim=2))
        return scores, coverage_logits
