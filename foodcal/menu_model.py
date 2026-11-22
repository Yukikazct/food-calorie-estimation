"""Dish-name-conditioned regression and food presence for one localized plate."""
import torch
from torch import nn


class MenuModel(nn.Module):
    def __init__(self, input_dim, dish_medians, total_median, *, spatial, hidden=96):
        super().__init__()
        self.spatial = spatial
        self.project = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim,hidden), nn.GELU())
        self.dishes = nn.Parameter(torch.randn(len(dish_medians),hidden)*.05)
        self.presence = nn.Linear(hidden,len(dish_medians))
        self.total = nn.Sequential(nn.Linear(hidden,hidden),nn.GELU(),nn.Dropout(.15),nn.Linear(hidden,1))
        self.weigh = nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,hidden),nn.GELU(),nn.Dropout(.15),nn.Linear(hidden,1))
        self.register_buffer("dish_medians", torch.as_tensor(dish_medians, dtype=torch.float32))
        self.register_buffer("total_median", torch.tensor(float(total_median)))
        for final in (self.total[-1], self.weigh[-1]):
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)

    def forward(self, features):
        encoded = self.project(features)
        plate, patches = encoded[:,0], encoded[:,1:]
        context = plate.unsqueeze(1)
        if self.spatial:
            weights = torch.softmax(torch.einsum("kh,bnh->bkn",self.dishes,patches),dim=-1)
            context = context + weights @ patches
        log_ratio = self.weigh(context+self.dishes).squeeze(-1).clamp(-2.5,2.5)
        grams = log_ratio.exp()*self.dish_medians
        total = self.total(plate).squeeze(-1).clamp(-2.5,2.5).exp()*self.total_median
        return total, grams, self.presence(plate)
