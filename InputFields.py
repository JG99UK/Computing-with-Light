"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Descroption: 
"""

import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def gaussian(std: float) -> torch.Tensor:
    """This creates a torch matrix with elements equal to their radial coordinate 
    from the centre and turns it into a 2D gaussian distribution around that point 
    with standard deviatio equal to paramater std.
    """
    # Makes two grids of size P by P containing the x and y coordinates of each pixel respectively 
    # with the origin centered on the pixel position of the centre of the grid.
    ys = torch.arange(- P//2, P//2, 1).to(DEVICE)
    xs = torch.arange(- P//2, P//2, 1).to(DEVICE)
    Y, X = torch.meshgrid(ys, xs, indexing="ij")
    # Makes a grid containing the radial coordinates of each pixel.
    R = (X**2 + Y**2)**0.5
    gaus = (1 / (std * (2 * pi)**0.5)) * torch.exp(- R**2 / (2 * std**2))
    complex_gaus = torch.complex(gaus, torch.zeros(P, P).to(DEVICE))
    norm_complex_gaus = normalise(complex_gaus)
    return norm_complex_gaus

def normalise(tensor : torch.Tensor):
    """This function normalises an input tensor"""
    norm_tensor = tensor / (torch.sum(abs(tensor)**2))**0.5
    return norm_tensor