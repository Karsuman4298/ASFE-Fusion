"""Separate downstream-classification interface; not trained without verified labels."""
import torch
from torch import nn

class RiskGuidedClassifier(nn.Module):
    def __init__(self,fused_dim,source_dim,num_classes):
        super().__init__();self.gate=nn.Sequential(nn.Linear(2,16),nn.GELU(),nn.Linear(16,1),nn.Sigmoid())
        self.classifier=nn.Sequential(nn.Linear(fused_dim+2*source_dim,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,num_classes))
    def forward(self,fused_features,ct_features,mri_features,risk_ct,risk_mri):
        risk=torch.stack([risk_ct,risk_mri],dim=-1);weights=self.gate(risk)
        selected=torch.cat([weights[...,0]*ct_features,weights[...,1]*mri_features],dim=-1)
        return self.classifier(torch.cat([fused_features,selected],dim=-1))
