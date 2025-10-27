"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Descroption: 
"""

import torch
import Functional  
from scipy import io
import matplotlib.pyplot as plt
from scipy import linalg

class Gaussian:
    def __init__(self, std, offset):
        self.std = std
        self.offset_x = offset[0]
        self.offset_y = offset[1]

    def gaussian(self, X, Y) -> torch.Tensor:
        """This creates a torch matrix with elements equal to their radial coordinate 
        from the centre and turns it into a 2D gaussian distribution around that point 
        with standard deviation equal to paramater std.
        """
        # Apply offset to centre
        X = X + self.offset_x
        Y = Y + self.offset_y
        # Makes a grid containing the radial coordinates of each pixel.
        R = (X**2 + Y**2)**0.5
        gaus = (1 / (self.std * (2 * torch.pi)**0.5)) * torch.exp(- R**2 / (2 * self.std**2))
        complex_gaus = gaus + 0j
        norm_complex_gaus = Functional.normalise(complex_gaus)
        return norm_complex_gaus
    
# ### Make this object oriented
def gen_speckle_input_set(fiber_modes: torch.Tensor, P, N) -> torch.Tensor:
    """This function generates a set of N orthogonal speckle modes from the input fiber modes. 
    Each speckle mode is a complex weighted sum of all the fiber modes.
    """
    torch.manual_seed(100)
    speckle_modes = torch.empty(0, P, P)
    # Generates a matrix of complex weights for the fiber modes each colomn is orthogonal and represents the set of weights for each speckle mode
    comp_weights = torch.complex(torch.randn(len(fiber_modes), N), torch.randn(len(fiber_modes), N))
    comp_weights = torch.from_numpy(linalg.orth(comp_weights))
    for i in range(N):
        speckle_mode = torch.zeros(P,P, dtype=torch.cfloat)
        for j, fiber_mode in enumerate(fiber_modes):
            speckle_mode += comp_weights[j,i] * fiber_mode 
        speckle_modes = torch.cat((speckle_modes, speckle_mode.unsqueeze(0)), dim=0)
    return speckle_modes

def gen_gaussian_output_set(n, std, pix_spacing, X, Y):
    P = X.shape[0]
    gauss_output_set = torch.empty(0, P, P)
    y_offset = 0
    x_offsets = torch.linspace(-P//4, P//4, n) * pix_spacing
    for x_offset in x_offsets:
        gauss = Gaussian(std, (x_offset, y_offset)).gaussian(X, Y).unsqueeze(dim=0)
        gauss_output_set = torch.cat((gauss_output_set, gauss), dim=0)
    return gauss_output_set
