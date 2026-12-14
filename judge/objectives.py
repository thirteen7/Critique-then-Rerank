"""Soft-target cross-entropy and Brier loss over Elephant answer slots."""

import torch


def slot_loss(logits, mask, targets, brier_weight):
    logp = torch.where(mask, torch.log_softmax(logits, dim=-1), 0.)
    ce = -(targets * logp).sum(dim=-1)
    probabilities = torch.where(mask, torch.softmax(logits, dim=-1), 0.)
    brier = (probabilities - targets).square().sum(dim=-1)
    return (ce + brier_weight * brier).mean(), ce.mean(), brier.mean(), probabilities
