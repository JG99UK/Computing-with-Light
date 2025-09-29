"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Descroption: 
"""

import torch

def loss_fn(output: torch.Tensor, target : torch.Tensor) -> torch.tensor:
    """Sums the difference between the intensity of corresponding pixels in the two outputs"""
    return torch.sum(abs(abs(target)**2 - abs(output)**2))
