import unittest
import numpy as np
import torch
from trace.losses import trace_objective
from trace.conformal import calibrate_crc, missed_evidence_loss, review_mask

class TraceCoreTest(unittest.TestCase):
    def test_masked_bce_and_gradients(self):
        x=torch.randn(2,1,8,8,requires_grad=True)
        y=torch.zeros_like(x); y[:,:,3,3]=1
        m=torch.ones_like(x,dtype=torch.bool);m[:,:,0,0]=False
        loss=trace_objective(x,y,m)['total'];loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertGreater(float(x.grad.abs().sum()),0)

    def test_masked_empty_target_has_finite_objective(self):
        x=torch.zeros(1,1,4,4,requires_grad=True);m=torch.zeros_like(x,dtype=torch.bool)
        r=trace_objective(x,torch.zeros_like(x),m)
        self.assertEqual(float(r['total']),0.)

    def test_review_sets_nested_and_crc_loss_monotone(self):
        r=np.array([.9,.6,.2]); u=np.array([1,1,1],bool)
        self.assertTrue(np.all(review_mask(r,.4)<=review_mask(r,.2)))
        losses=[missed_evidence_loss(r,u,t) for t in (.9,.7,.4,.1)]
        self.assertTrue(np.all(np.diff(losses)<=0))

    def test_crc_fallback_and_selection(self):
        risk=[np.array([.9,.1]),np.array([.8,.2]),np.array([.7,.3])]
        fail=[np.array([1,0]),np.array([1,0]),np.array([1,0])]
        result=calibrate_crc(risk,fail,[.9,.7,.5,.3,0.],alpha=.5)
        self.assertLessEqual(result['bound'],.5)
        tiny=calibrate_crc(risk,fail,[.9,.7],alpha=.01)
        self.assertEqual(tiny['fallback'],'full_review')

if __name__=='__main__': unittest.main()
