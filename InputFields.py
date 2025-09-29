"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Descroption: 
"""

import torch

class Gaussian:
    def __init__(self, std):
        self.std = std

    def gaussian(self, X, Y) -> torch.Tensor:
        """This creates a torch matrix with elements equal to their radial coordinate 
        from the centre and turns it into a 2D gaussian distribution around that point 
        with standard deviation equal to paramater std.
        """
        # Makes a grid containing the radial coordinates of each pixel.
        R = (X**2 + Y**2)**0.5
        gaus = (1 / (self.std * (2 * torch.pi)**0.5)) * torch.exp(- R**2 / (2 * self.std**2))
        complex_gaus = gaus + 0j
        norm_complex_gaus = normalise(complex_gaus)
        return norm_complex_gaus

def normalise(tensor : torch.Tensor):
    """This function normalises an input tensor"""
    norm_tensor = tensor / (torch.sum(abs(tensor)**2))**0.5
    return norm_tensor