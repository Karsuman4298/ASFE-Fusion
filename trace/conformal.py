"""Finite-grid CRC review calibration for synthetic fixtures and exploratory use."""
import numpy as np

def review_mask(risk, threshold):
    """Nested review set: threshold decreases -> set can only expand."""
    return np.asarray(risk)>=float(threshold)

def missed_evidence_loss(risk, evidence_failure, threshold):
    u=np.asarray(evidence_failure,dtype=bool); c=review_mask(risk,threshold)
    return 0.0 if not u.any() else float(np.logical_and(u,~c).sum()/u.sum())

def calibration_losses(risk_cases, failure_cases, thresholds):
    losses=np.array([[missed_evidence_loss(r,u,t) for t in thresholds]
                     for r,u in zip(risk_cases,failure_cases)],dtype=float)
    if np.any(np.diff(losses,axis=1)>1e-12):
        raise ValueError('CRC loss must be non-increasing as review threshold decreases')
    return losses

def calibrate_crc(risk_cases, failure_cases, thresholds, alpha):
    """Choose max threshold whose corrected empirical bound is <= alpha.

    Candidate thresholds are sorted descending; lower thresholds mean more review.
    Correction is (sum(loss_i)+1)/(n+1), B=1.
    """
    ts=np.asarray(sorted(set(float(x) for x in thresholds),reverse=True))
    losses=calibration_losses(risk_cases,failure_cases,ts)
    n=len(risk_cases)
    bounds=(losses.sum(0)+1)/(n+1)
    valid=np.flatnonzero(bounds<=alpha)
    if not len(valid):
        return {'threshold':float('-inf'),'bound':float(bounds[-1]),'fallback':'full_review','losses':losses}
    j=int(valid[0])
    return {'threshold':float(ts[j]),'bound':float(bounds[j]),'fallback':None,'losses':losses}
