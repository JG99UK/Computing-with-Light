"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Descroption: 
"""

import torch

def intensity_loss(output: torch.Tensor, target : torch.Tensor) -> torch.tensor:
    """Sums the difference between the intensity of corresponding pixels in the two outputs"""
    return torch.sum(abs(abs(target)**2 - abs(output)**2))

def noise_intensity_loss(output: torch.Tensor, target : torch.Tensor, noise : torch.Tensor):
    return torch.sum(abs(abs(abs(target)**2 + noise) - abs(output)**2))