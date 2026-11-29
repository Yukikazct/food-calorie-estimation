"""Lightweight DFood-TJ menu heads and unordered matching loss."""

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F


class SetDishHead(nn.Module):
    """Each slot can claim one dish or no dish; visible and missed regions share the scene."""
    def __init__(self, labels, num_hidden):
        super().__init__()
        self.category = nn.Linear(384, labels+1)
        self.context = nn.Linear(384, labels+1)
        self.hidden_queries = nn.Parameter(torch.randn(num_hidden,384) * .02)
        self.hidden_bias = nn.Parameter(torch.randn(num_hidden,labels+1) * .10)
        self.hidden_projection = nn.Linear(384, labels+1)
        self.attention_gate = nn.Parameter(torch.zeros(num_hidden,1))
        self.context_gate = nn.Parameter(torch.zeros(labels+1))

    def forward(self, regions, mask, whole):
        scene = self.context(whole * 18)
        local = self.category(regions * 15) + self.context_gate.sigmoid() * scene[:,None]
        # A whole-image key keeps the hidden-query attention valid with no visible regions.
        keys = torch.cat((regions, whole[:,None]), dim=1)
        keymask = F.pad(mask, (0,1), value=True)
        attention = (keys @ F.normalize(self.hidden_queries,dim=-1).T * 14).masked_fill(~keymask[:,:,None], -1.e4)
        view = attention.softmax(1).transpose(1,2) @ keys
        hidden = scene[:,None] + self.hidden_bias + self.attention_gate.sigmoid() * self.hidden_projection(view * 15)
        return torch.cat((local,hidden),dim=1), F.pad(mask,(0,len(self.hidden_queries)),value=True)

    def probabilities(self, regions, mask, whole):
        values, valid = self(regions,mask,whole)
        prob = values.softmax(-1)[:,:,:-1] * valid[:,:,None]
        # Marginal dish presence from all label slots, stable when one slot dominates.
        return -torch.expm1(torch.log1p(-prob.clamp(max=1.-1.e-7)).sum(1))


def set_loss(logits, valid, targets, positive_weights=None):
    n,d,c=logits.shape
    null=c-1
    assignments=np.full((n,d), null, dtype=np.int64)
    probs=logits.log_softmax(-1)
    # For an assigned slot, replace its weighted background CE with a class CE.
    gains=(probs[:,:,:-1] - .25*probs[:,:,null,None]).detach().numpy()
    valid_idx=valid.numpy()
    for i, labels in enumerate(targets):
        slots=np.flatnonzero(valid_idx[i])
        if len(slots)<len(labels):
            raise ValueError("Insufficient proposal and latent slots for the measured training menu")
        rows,columns=linear_sum_assignment(gains[i][np.ix_(slots,labels)], maximize=True)
        assignments[i, slots[rows]]=labels[columns]
    y=torch.from_numpy(assignments)
    chosen=probs.gather(-1,y[:,:,None]).squeeze(-1)
    if positive_weights is None:
        w = valid * torch.where(y == null, .25, 1.)
    else:
        class_weights = torch.cat((positive_weights, positive_weights.new_tensor([.25])))
        w = valid * class_weights[y]
    return -(chosen*w).sum()/w.sum()


def energy_loss_weights(fitting_grams, kcal_per_100g):
    """Scale each observed dish by its typical reference portion energy."""
    grams = np.asarray(fitting_grams)
    density = np.asarray(kcal_per_100g, dtype=np.float64)
    if (grams.ndim != 2 or density.shape != (grams.shape[1],)
            or not np.isfinite(grams).all() or (grams < 0).any()
            or not np.isfinite(density).all() or (density < 0).any()):
        raise ValueError("Invalid fitting portions or recipe energy densities")
    observed = grams > 0
    energy = grams * (density / 100)
    if not observed.any():
        raise ValueError("No measured portions in the fitting groups")
    scale = np.median(energy[observed])
    if scale <= 0:
        raise ValueError("Fitting portions need a positive median reference energy")
    weights = np.ones(len(density), dtype=np.float32)
    for column in np.flatnonzero(observed.any(axis=0)):
        typical = np.median(energy[observed[:, column], column])
        weights[column] = np.clip(typical / scale, .5, 2.)
    return torch.from_numpy(weights)


def error_by_dish(predicted, actual, density):
    """Count omissions and extras and their contribution using the same recipe densities."""
    omitted = (actual > 0) & (predicted == 0)
    extra = (actual == 0) & (predicted > 0)
    return np.stack((
        omitted.sum(axis=0), extra.sum(axis=0),
        (actual * omitted).sum(axis=0) * (density / 100),
        (predicted * extra).sum(axis=0) * (density / 100),
    ), axis=-1)


def ranked_errors(codes, values):
    ordered = np.argsort(-values[:, 2], kind="stable")
    return [
        {"food_id": int(codes[i]), "missed": int(values[i, 0]), "extra": int(values[i, 1]),
         "missed_kcal": float(values[i, 2]), "extra_kcal": float(values[i, 3])}
        for i in ordered if values[i, 0] or values[i, 1]
    ]


class RegionBags(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.category = nn.Linear(384, classes + 1)
        self.selection = nn.Linear(384, classes)
        self.whole = nn.Linear(384, classes)
        self.local_strength = nn.Parameter(torch.ones(classes))

    def forward(self, regions, mask, whole):
        local = self.category(regions * 15).softmax(-1)[:, :, :-1]
        priority = self.selection(regions * 15).masked_fill(~mask[:, :, None], -1e4)
        evidence = (local * priority.softmax(1) * mask[:, :, None]).sum(1)
        # Center absence of region evidence on the initial uniform class prior.
        ratio = torch.log1p(evidence * (evidence.shape[-1] + 1)) - np.log(2.)
        return self.whole(whole * 18) + self.local_strength * ratio
