#!/usr/bin/env python3
"""Small S2-only matched encoders; this module never opens datasets or labels.

The mask means a physically planned cell/date passed optical quality screening.
Real acquisition DOY, not tensor slot, is the only temporal position input.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SPECIES = ("MA", "KS", "KU", "LV", "LM", "HB", "OTHER")
FEATURE_NAMES = ("B02", "B03", "B04", "B08", "B05", "B06", "B07", "B8A", "B11", "B12",
                 "native10m_B02_std", "native10m_B03_std", "native10m_B04_std", "native10m_B08_std",
                 "native10m_B02_finite_fraction", "native10m_B03_finite_fraction",
                 "native10m_B04_finite_fraction", "native10m_B08_finite_fraction")
# The four finite-fraction channels are 1 for every accepted observation (an observation is
# accepted only when all four 10 m subpixels are valid), so compact models leave them out.
LIVE_FEATURES = FEATURE_NAMES[:14]
ARMS = ("optical_mean", "optical_mean_wide", "optical_temporal")


def validate_inputs(values, valid, dates, feature_names=FEATURE_NAMES):
    """Call once on native CPU arrays before scaling; padding may contain NaN."""
    if tuple(map(str, feature_names)) != FEATURE_NAMES:
        raise ValueError("exact optical18 feature order required")
    if values.ndim != 4 or values.shape[-1] != 18 or min(values.shape[:3]) < 1:
        raise ValueError("nonempty N x P x T x18 optical cube required")
    if valid.shape != values.shape[:-1] or valid.dtype != np.bool_:
        raise ValueError("bool N x P x T optical mask required")
    if dates.shape != (len(values), values.shape[2]):
        raise ValueError("N x T real acquisition DOY required")
    if not np.isfinite(values[valid]).all():
        raise ValueError("valid observation has missing spectral channels")
    d = dates[valid.any(1)]
    if not np.isfinite(d).all() or ((d < 1) | (d > 366)).any():
        raise ValueError("observed dates must be DOY in [1,366]")


def date_features(dates, observed_dates):
    # Unobserved/padded NaN dates are sanitized before trigonometric operations.
    d = torch.where(observed_dates, dates, torch.zeros_like(dates))
    phase = d * (2 * np.pi / 365.25)
    return torch.stack((phase.sin(), phase.cos(), (2 * phase).sin(),
                        (2 * phase).cos(), (d - 182.5) / 183.5), -1)


def masked_softmax(logits, valid):
    weights = logits.masked_fill(~valid, -1e4).softmax(-1) * valid.to(logits.dtype)
    return weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)


def _prior(values, width):
    p = torch.as_tensor(values, dtype=torch.float32)
    if p.shape != (width,) or not torch.isfinite(p).all() or (p < 0).any() or not torch.isclose(p.sum(), torch.tensor(1.)):
        raise ValueError("prior must be a finite probability simplex")
    return p


class OpticalCompositionModel(nn.Module):
    """Date-aware observation mean or per-cell temporal attention; same heads.

    Optical_mean uses the same nonlinear spectral/date token projection as the
    temporal arm. It is a dated observation-mean ablation, not a raw band mean.
    No registry context, annual embedding, height, region or coordinates enter.
    """
    def __init__(self, arm, composition_prior, dominant_prior=None, purity_prior=.5,
                 hidden=None, heads=4, cell_inside=False, compact=False, extra_layers=(0, 0, 0)):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        hidden = (66 if arm == "optical_mean_wide" else 48) if hidden is None else hidden
        if hidden < 8 or (arm == "optical_temporal" and hidden % heads):
            raise ValueError("hidden must be >=8 and divisible by temporal heads")
        if not 0 <= purity_prior <= 1:
            raise ValueError("purity_prior must be a train-only probability")
        self.arm, self.hidden, self.heads = arm, hidden, heads
        # Optional per-cell input, off by default (earlier checkpoints have none). True: 1 for a cell
        # wholly inside the stand polygon, 0 for an edge cell (only its center inside). "coverage":
        # the share of the cell's area inside the polygon, 0-1.
        self.cell_inside = cell_inside
        # compact: only the 14 live optical values and the 5 date features enter. Otherwise the
        # original 41 inputs: 18 optical values, 18 visibility flags (always 1 outside masked
        # pretraining) and the 5 date features.
        self.compact = compact
        # extra_layers: more hidden layers (Linear + GELU) in the observation, cell and stand stage.
        # (0, 0, 0) is the original network.
        self.extra_layers = tuple(int(n) for n in extra_layers)
        if len(self.extra_layers) != 3 or min(self.extra_layers) < 0:
            raise ValueError("extra_layers must be three counts >= 0")

        def more(count):
            return [layer for _ in range(count) for layer in (nn.Linear(hidden, hidden), nn.GELU())]

        self.observation = nn.Sequential(nn.Linear(len(LIVE_FEATURES) + 5 if compact else 41, hidden), nn.GELU(),
                                         nn.Linear(hidden, hidden), nn.GELU(), *more(self.extra_layers[0]))
        if arm == "optical_temporal":
            self.qkv = nn.Linear(hidden, 3 * hidden)
            self.attention_out = nn.Linear(hidden, hidden)
            self.temporal_norm = nn.LayerNorm(hidden)
        self.cell = nn.Sequential(nn.Linear(hidden + int(bool(cell_inside)), hidden), nn.GELU(), *more(self.extra_layers[1]))
        self.stand = nn.Sequential(nn.Linear(2 * hidden + 2 + int(bool(cell_inside)), hidden), nn.GELU(), *more(self.extra_layers[2]))
        if cell_inside == "coverage":
            # Pooling weight of a cell = exp(-softplus(coverage_decay) * (1 - coverage)): 1 for a
            # whole cell, about 0.95 for a cell that is 60 % inside at the start.
            self.coverage_decay = nn.Parameter(torch.tensor(-2.0))
        elif cell_inside:
            # Weight of an edge cell in the pooling over cells, sigmoid(3) = 0.95 at the start.
            self.edge_weight = nn.Parameter(torch.tensor(3.0))
        self.composition_head = nn.Linear(hidden, 7)
        self.dominant_head = nn.Linear(hidden, 7)
        self.purity_head = nn.Linear(hidden, 1)
        if not compact:
            self.reconstruction_head = nn.Linear(hidden, 18)
        self.register_buffer("composition_prior", _prior(composition_prior, 7))
        self.register_buffer("dominant_prior", _prior(np.full(7, 1 / 7) if dominant_prior is None else dominant_prior, 7))
        self.register_buffer("purity_prior", torch.tensor(float(purity_prior)))

    def _encode(self, x, mask, dates, feature_visible=None):
        channels = len(LIVE_FEATURES) if self.compact else 18
        if x.ndim != 4 or x.shape[-1] != channels or mask.shape != x.shape[:-1] or mask.dtype != torch.bool:
            raise ValueError(f"x[B,P,T,{channels}], mask[B,P,T] bool required")
        b, p, t, _ = x.shape
        if dates.shape != (b, t) or t == 0 or p == 0:
            raise ValueError("nonempty date and cell axes; dates[B,T] required")
        if self.compact:
            if feature_visible is not None:
                raise ValueError("masked reconstruction needs a model with the full inputs (compact=False)")
            safe_x = torch.where(mask[..., None], x, torch.zeros_like(x))
            d = date_features(dates.to(x.dtype), mask.any(1))[:, None].expand(b, p, t, 5)
            h = self.observation(torch.cat((safe_x, d), -1))
        else:
            if feature_visible is None:
                feature_visible = mask[..., None].expand_as(x)
            if feature_visible.shape != x.shape or feature_visible.dtype != torch.bool:
                raise ValueError("feature visibility must be bool with spectral cube shape")
            visible = feature_visible & mask[..., None]
            safe_x = torch.where(visible, x, torch.zeros_like(x))
            d = date_features(dates.to(x.dtype), mask.any(1))[:, None].expand(b, p, t, 5)
            h = self.observation(torch.cat((safe_x, visible.to(x.dtype), d), -1))
        if self.arm == "optical_temporal":
            width = self.hidden // self.heads
            q, k, v = self.qkv(h).reshape(b, p, t, 3, self.heads, width).unbind(3)
            q, k, v = (a.transpose(2, 3) for a in (q, k, v))
            logits = q @ k.transpose(-1, -2) / np.sqrt(width)
            weights = masked_softmax(logits, mask[:, :, None, None, :])
            attended = (weights @ v).transpose(2, 3).reshape(b, p, t, self.hidden)
            h = self.temporal_norm(h + self.attention_out(attended))
        return torch.where(mask[..., None], h, torch.zeros_like(h))

    def forward(self, x, mask, dates, return_aux=False, inside=None):
        h = self._encode(x, mask, dates)
        present = mask.any(2)
        h = h.sum(2) / mask.sum(2).clamp_min(1)[..., None]
        if self.cell_inside:
            if inside is None or inside.shape != present.shape:
                raise ValueError("inside[B,P] required by a model built with cell_inside")
            flag = inside.to(x.dtype)
            h = self.cell(torch.cat((h, flag[..., None]), -1))
        else:
            h = self.cell(h)
        h = torch.where(present[..., None], h, torch.zeros_like(h))
        count = present.sum(1).clamp_min(1)[:, None]
        if self.cell_inside:
            if self.cell_inside == "coverage":
                # Partly covered cells count less, by a learned rate.
                weight = torch.exp(-F.softplus(self.coverage_decay) * (1 - flag)) * present
            else:
                # Edge cells count with a learned weight below 1; a stand of edge cells only is unaffected.
                weight = (flag + (1 - flag) * self.edge_weight.sigmoid()) * present
            total = weight.sum(1).clamp_min(1e-6)[:, None]
            mean = (h * weight[..., None]).sum(1) / total
            variance = ((h.square() * weight[..., None]).sum(1) / total - mean.square()).clamp_min(0)
        else:
            mean = h.sum(1) / count
            variance = (h.square().sum(1) / count - mean.square()).clamp_min(0)
        # Subtract sqrt(eps): exact zero for zero variance; finite derivative.
        std = (variance + 1e-6).sqrt() - 1e-3
        # Padding-invariant coverage: fractions over observed date slots/cells.
        slots = mask.any(1).sum(1).clamp_min(1)
        observations = mask.sum((1, 2)).to(x.dtype)
        coverage = torch.stack((torch.log1p(present.sum(1).to(x.dtype)) / np.log(50),
                                observations / (count[:, 0] * slots)), 1)
        if self.cell_inside:  # share of the stand's observed cells that are wholly inside (or their mean coverage)
            coverage = torch.cat((coverage, ((flag * present).sum(1) / count[:, 0])[:, None]), 1)
        pooled = self.stand(torch.cat((mean, std, coverage), -1))
        observed = present.any(1)
        composition = self.composition_head(pooled).softmax(-1)
        dominant = self.dominant_head(pooled).softmax(-1)
        purity = self.purity_head(pooled).squeeze(-1).sigmoid()
        composition = torch.where(observed[:, None], composition, self.composition_prior[None])
        dominant = torch.where(observed[:, None], dominant, self.dominant_prior[None])
        purity = torch.where(observed, purity, self.purity_prior)
        aux = {"dominant": dominant, "purity": purity, "observed": observed}
        return (composition, aux) if return_aux else composition

    def reconstruction(self, x, mask, dates, withheld):
        """Hide features before encoding; never pass targets through the encoder.

        `mask` remains the original optical quality mask. Withheld date tokens
        retain their actual dates and zero-visible flags, but no withheld bands.
        The caller retains detached x and the target mask for loss calculation.
        """
        if self.compact:
            raise ValueError("masked reconstruction needs a model with the full inputs (compact=False)")
        if withheld.shape != x.shape or withheld.dtype != torch.bool:
            raise ValueError("withheld must be bool B x P x T x18")
        visible = mask[..., None] & ~withheld
        return self.reconstruction_head(self._encode(x, mask, dates, visible))

    def parameter_counts(self):
        all_parameters = sum(p.numel() for p in self.parameters())
        decoder = 0 if self.compact else sum(p.numel() for p in self.reconstruction_head.parameters())
        return {"all": all_parameters, "supervised": all_parameters - decoder,
                "reconstruction_decoder": decoder, "hidden": self.hidden}


def targets_from_composition(composition, purity_threshold=.8):
    """Convert shares into a tied dominant distribution and named-species purity.

    This direction is valid; a supplied dominant distribution must never be
    inverted into a composition target. A tie splits dominant label mass.
    """
    _validate_simplex(composition)
    if not 0 <= purity_threshold <= 1:
        raise ValueError("invalid fixed purity threshold")
    maximum = composition.max(-1, keepdim=True).values
    ties = (composition == maximum).to(composition.dtype)
    # OTHER can be the dominant group. The purity head describes the named six.
    named_pure = composition[:, :-1].amax(dim=-1) >= purity_threshold
    return ties / ties.sum(-1, keepdim=True), named_pure.to(composition.dtype)


def _validate_simplex(target):
    if target.ndim != 2 or target.shape[1] != 7 or not torch.isfinite(target).all() or (target < 0).any():
        raise ValueError("finite nonnegative B x7 target required")
    if not torch.allclose(target.sum(-1), torch.ones_like(target[:, 0]), atol=1e-5, rtol=0):
        raise ValueError("target rows must sum to1")


def multitask_loss(prediction, aux, composition_target=None, dominant_target=None,
                   purity_target=None, dominant_weight=.25, purity_weight=.1, validate_targets=True):
    """Per-stand losses; auxiliary weights0 yields composition-only supervision.

    Dominant-only rows can train the classifier without fabricated shares.
    Batches with differing label availability should be collated separately.
    validate_targets=False skips the value checks of the targets (each waits for the GPU); only for
    callers that checked fixed targets once beforehand. Shape checks always run.
    """
    if dominant_weight < 0 or purity_weight < 0:
        raise ValueError("nonnegative loss weights required")
    loss = prediction.sum(1) * 0
    terms = {}
    if composition_target is not None:
        if validate_targets:
            _validate_simplex(composition_target)
        if composition_target.shape != prediction.shape:
            raise ValueError("composition target shape differs")
        ce = -(composition_target * prediction.clamp_min(1e-7).log()).sum(1)
        brier = (prediction - composition_target).square().sum(1)
        huber = F.smooth_l1_loss(prediction, composition_target, beta=.05, reduction="none").sum(1) / 2
        terms["composition"] = ce + brier + .25 * huber
        loss = loss + terms["composition"]
    if dominant_target is not None and dominant_weight:
        if validate_targets:
            _validate_simplex(dominant_target)
        if dominant_target.shape != prediction.shape:
            raise ValueError("dominant target shape differs")
        terms["dominant"] = -(dominant_target * aux["dominant"].clamp_min(1e-7).log()).sum(1)
        loss = loss + dominant_weight * terms["dominant"]
    if purity_target is not None and purity_weight:
        if purity_target.shape != aux["purity"].shape or (validate_targets and (
                not torch.isfinite(purity_target).all() or ((purity_target < 0) | (purity_target > 1)).any())):
            raise ValueError("finite B purity probabilities required")
        terms["purity"] = F.binary_cross_entropy(aux["purity"].clamp(1e-7, 1 - 1e-7), purity_target, reduction="none")
        loss = loss + purity_weight * terms["purity"]
    if not terms:
        raise ValueError("at least one active, real label target required")
    return loss, terms


def make_pretraining_mask(mask, spectral_fraction=.15, date_fraction=.15, generator=None):
    """Seeded corruption, generated on CPU; use only buffered training stands.

    Entire acquisition dates are hidden across all cells with date_fraction.
    Additional channels are hidden independently. Keep one observed date per
    nonempty cell fully visible so SSL is conditioned on actual optical data.
    """
    if mask.dtype != torch.bool or mask.ndim != 3 or mask.device.type != "cpu":
        raise ValueError("pretraining corruption expects CPU bool B x P x T")
    if not 0 <= spectral_fraction < 1 or not 0 <= date_fraction < 1:
        raise ValueError("corruption fractions must be in [0,1)")
    b, p, t = mask.shape
    whole_date = torch.rand((b, 1, t, 1), generator=generator) < date_fraction
    spectral = torch.rand((b, p, t, 18), generator=generator) < spectral_fraction
    withheld = (whole_date | spectral) & mask[..., None]
    # First observed physical acquisition; selection depends only on the mask.
    first = mask.to(torch.int64).argmax(2)
    anchor = F.one_hot(first, t).bool() & mask
    return withheld & ~anchor[..., None]


def reconstruction_loss(reconstructed, target, withheld, valid):
    """Mean per-stand Huber over withheld, originally quality-valid channels."""
    if reconstructed.shape != target.shape or withheld.shape != target.shape or valid.shape != target.shape[:-1]:
        raise ValueError("reconstruction shapes differ")
    selected = withheld & valid[..., None]
    safe = torch.where(selected, target.detach(), torch.zeros_like(target))
    errors = F.smooth_l1_loss(torch.where(selected, reconstructed, torch.zeros_like(reconstructed)),
                              safe, beta=1., reduction="none")
    count = selected.sum((1, 2, 3))
    return errors.sum((1, 2, 3)) / count.clamp_min(1), count > 0


def smoke():
    """Synthetic CPU QA only; no fit, datasets, targets or registry files read."""
    torch.set_num_threads(2)
    torch.manual_seed(42)
    x = torch.randn(4, 49, 7, 18)
    mask = torch.rand(4, 49, 7) > .35
    mask[0] = False
    mask[1, 1:] = False
    dates = torch.tensor([75., 105., 151., 189., 233., 277., 310.]).expand(4, -1).clone()
    x[~mask] = float("nan")
    dates[0] = float("nan")
    y = torch.rand(4, 7); y /= y.sum(1, keepdim=True)
    y[1] = torch.tensor([.5, .5, 0, 0, 0, 0, 0])
    y[2] = torch.tensor([.1, 0, 0, 0, 0, 0, .9])
    y[3] = torch.tensor([0, .8, 0, 0, 0, 0, .2])
    dominant, purity = targets_from_composition(y)
    assert torch.equal(dominant[1], y[1])
    assert dominant[2, -1] == 1 and purity[2] == 0 and purity[3] == 1
    prior = np.full(7, 1 / 7, np.float32)
    reports = {}
    for arm in ARMS:
        model = OpticalCompositionModel(arm, prior).eval()
        pred, aux = model(x, mask, dates, return_aux=True)
        assert torch.isfinite(pred).all() and torch.allclose(pred.sum(1), torch.ones(4))
        assert torch.equal(pred[0], model.composition_prior)
        perm = torch.tensor([5, 2, 1, 6, 3, 0, 4])
        permuted = model(x[:, :, perm], mask[:, :, perm], dates[:, perm])
        assert torch.allclose(pred, permuted, atol=2e-6, rtol=0)
        xp = F.pad(x, (0, 0, 0, 3, 0, 2), value=float("nan"))
        mp = F.pad(mask, (0, 3, 0, 2), value=False)
        dp = F.pad(dates, (0, 3), value=float("nan"))
        assert torch.allclose(pred, model(xp, mp, dp), atol=2e-6, rtol=0)
        loss, _ = multitask_loss(pred, aux, y, dominant, purity)
        loss.mean().backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        # Classifier-only supervision produces no composition-head gradient.
        model.zero_grad(set_to_none=True)
        pred, aux = model(x, mask, dates, return_aux=True)
        closs, _ = multitask_loss(pred, aux, dominant_target=dominant, purity_weight=0)
        closs.mean().backward()
        assert model.composition_head.weight.grad is None or not model.composition_head.weight.grad.any()
        withheld = make_pretraining_mask(mask, generator=torch.Generator().manual_seed(17))
        reconstructed = model.reconstruction(x, mask, dates, withheld)
        changed = torch.where(withheld, torch.full_like(x, 1e5), x)
        assert torch.equal(reconstructed, model.reconstruction(changed, mask, dates, withheld))
        rloss, usable = reconstruction_loss(reconstructed, x, withheld, mask)
        assert torch.isfinite(rloss).all() and not usable[0]
        model.zero_grad(set_to_none=True)
        rloss[usable].mean().backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        reports[arm] = {**model.parameter_counts(), "supervised_loss": float(loss.mean().detach()),
                        "reconstruction_loss": float(rloss[usable].mean().detach())}
    return {"status": "passed", "device": "cpu", "synthetic_only": True,
            "datasets_read": [], "model_fits": 0, "arms": reports,
            "checks": ["all_missing_prior", "finite_forward_backward", "date_slot_permutation",
                       "cell_date_padding_invariance", "tie_dominant", "classifier_only_no_composition_gradient",
                       "withheld_content_invariance", "finite_reconstruction_backward"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = smoke()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as stream:
            json.dump(report, stream, indent=2); stream.write("\n")
    print(json.dumps(report, indent=2))
