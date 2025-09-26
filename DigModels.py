"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Descroption: 
"""

from torch.fft import fft2, ifft2, fftshift, ifftshift
import torch
from torch import nn
import matplotlib.pyplot as plt

#check to see if a GPU is availiable to use, if not a CPU is used
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

