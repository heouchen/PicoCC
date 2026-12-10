"""Epoch-end EMA without extra network forwards or optimizer feedback."""

import copy
import math

import torch


class EpochEMA:
    def __init__(self, model, *, half_life_epochs=10, start_epoch=5):
        if half_life_epochs <= 0 or start_epoch < 1:
            raise ValueError("EMA needs a positive half life and start epoch")
        self.model = copy.deepcopy(model).requires_grad_(False)
        self.decay = math.exp(-math.log(2) / half_life_epochs)
        self.start_epoch = start_epoch
        self.epoch = 0

    @torch.no_grad()
    def update(self, model, epoch):
        if epoch != self.epoch + 1:
            raise ValueError("EMA must update exactly once after each completed epoch")
        source, target = model.state_dict(), self.model.state_dict()
        if source.keys() != target.keys():
            raise ValueError("EMA model state differs from the training model")
        for name, value in source.items():
            if epoch <= self.start_epoch or not value.is_floating_point():
                target[name].copy_(value)
            else:
                target[name].mul_(self.decay).add_(value, alpha=1 - self.decay)
        self.epoch = epoch
        return self.model
