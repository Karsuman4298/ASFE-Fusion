"""Frozen-ASFE feature aggregation and modality-specific regional risk heads."""
import torch
from torch import nn
import torch.nn.functional as F


class SpatialFrequencyRisk(nn.Module):
    """Project measured ASFE scales to a common grid and predict CT/MRI risks."""
    def __init__(self, channels=(112,160,208,256), hidden=16, out_size=16):
        super().__init__()
        self.out_size=out_size
        self.ct_proj=nn.ModuleList([nn.Conv2d(c*4,hidden,1) for c in channels])
        self.mri_proj=nn.ModuleList([nn.Conv2d(c*4,hidden,1) for c in channels])
        self.ct_head=self._head(hidden*4)
        self.mri_head=self._head(hidden*4)

    @staticmethod
    def _head(in_ch):
        return nn.Sequential(nn.Conv2d(in_ch,64,3,padding=1),nn.GELU(),
            nn.Conv2d(64,32,3,padding=1),nn.GELU(),nn.Conv2d(32,1,1))

    def _stream(self, features, modality):
        enc=features['modality_1' if modality=='CT' else 'modality_2']
        freq=features['frequency_modality_1' if modality=='CT' else 'frequency_modality_2']
        spatial=features['spatial']; fused=features['fused_scales']
        # Actual ASFE tensors show fused scale has 2*C channels. Reduce it to C.
        projected=[]
        projs=self.ct_proj if modality=='CT' else self.mri_proj
        for i,(e,f,s,z,proj) in enumerate(zip(enc,freq,spatial,fused,projs)):
            if z.shape[1] != 2*e.shape[1]:
                raise ValueError(f'Unexpected fused/encoder channels at scale {i}: {z.shape} vs {e.shape}')
            z=z[:,:e.shape[1]]+z[:,e.shape[1]:]
            e=F.adaptive_avg_pool2d(e,(self.out_size,self.out_size))
            f=F.adaptive_avg_pool2d(f,(self.out_size,self.out_size))
            s=F.adaptive_avg_pool2d(s,(self.out_size,self.out_size))
            z=F.adaptive_avg_pool2d(z,(self.out_size,self.out_size))
            diff=torch.abs(e-s)
            # SFEF scale has 2*C channels in the observed checkpoint; sum halves
            # into a C-channel representation without changing the ASFE module.
            q=proj(torch.cat([e,f,diff,z],dim=1))
            projected.append(q)
        return torch.cat(projected,dim=1)

    def forward(self, features):
        ct=self._stream(features,'CT');mri=self._stream(features,'MRI')
        return {'risk_logits_ct':self.ct_head(ct),'risk_logits_mri':self.mri_head(mri),
                'risk_ct':torch.sigmoid(self.ct_head(ct)), 'risk_mri':torch.sigmoid(self.mri_head(mri))}
