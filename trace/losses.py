"""Exploratory masked risk losses; these do not modify ASFE training loss."""
import torch
import torch.nn.functional as F

def trace_objective(logits, targets, valid_mask, review_threshold=.5, beta=.1, gamma=.1):
    valid=valid_mask.bool()
    if not valid.any():
        zero=logits.sum()*0
        return {'total':zero,'bce':zero,'miss':zero,'review':zero}
    bce=F.binary_cross_entropy_with_logits(logits[valid],targets[valid].float())
    risk=torch.sigmoid(logits)
    soft_review=torch.sigmoid((risk-review_threshold)/.05)
    # Eligible failures outside reviewed locations; normalized to remain bounded.
    miss=((targets.float()*valid.float())*(1-soft_review)).sum()/(targets.float()*valid.float()).sum().clamp_min(1)
    review=(soft_review*valid.float()).sum()/valid.float().sum().clamp_min(1)
    total=bce+beta*miss+gamma*review
    return {'total':total,'bce':bce,'miss':miss,'review':review}
