"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Descroption: 
"""

from torch.fft import fft2, ifft2, fftshift, ifftshift
import torch
from torch import nn

class MPLC(nn.Module):
    
    def __init__(self, axial_pos : torch.Tensor, x_tilt : torch.Tensor, y_tilt : torch.Tensor, a_1 : torch.Tensor, a_2 : torch.Tensor,
                  Z_1 : torch.Tensor, Z_2 : torch.Tensor, phase_masks: torch.Tensor, output_pos : torch.Tensor, z_const : float,
                  k_Zs : torch.Tensor, As : torch.Tensor, Bs : torch.Tensor) -> None:
        """This method initialises a system object by passing in an initial phase tilt angle 
        and a phase mask to be displayed on the modulator"""
        super().__init__()
        # Define MPLC parameters: axial, lateral positions and aberration coefficients.
        self.x_tilt = nn.Parameter(x_tilt)
        self.y_tilt = nn.Parameter(y_tilt)
        self.axial_pos = nn.Parameter(axial_pos)
        self.a_1 = nn.Parameter(a_1)
        self.a_2 = nn.Parameter(a_2)

        self.phase_masks = phase_masks
        self.output_pos = output_pos
        self.z_const = z_const
        self.Z_1 = Z_1
        self.Z_2 = Z_2
        self.k_Zs = k_Zs
        self.As = As
        self.Bs = Bs
        
    def forward(self, field: torch.Tensor) -> torch.Tensor:
        """Forward propagates an input field through free space, through a laterally displaced 
        phase mask and then through free space to an output plane."""
        free_space_propagator_1 = torch.exp(1j * self.k_Zs * self.axial_pos)
        free_space_propagator_2 = torch.exp(1j * self.k_Zs * (self.output_pos - self.axial_pos))
        aberration = ((self.a_1 * self.Z_1 + self.a_2 * self.Z_2) * self.z_const) % (2 * torch.pi)
        phase_tilts = (self.As * torch.sin(self.x_tilt) + self.Bs * torch.sin(self.y_tilt)) % (2 * torch.pi)
        phase_tilts_back = (self.As * torch.sin(-self.x_tilt) + self.Bs * torch.sin(-self.y_tilt)) % (2 * torch.pi)

        # Propagate to first phase mask
        field = fftshift(fft2(ifftshift(field))) # Converts real-space field to k-space field.
        field = free_space_propagator_1 * field  # Applys the transfer function of free-space.
        field = torch.exp(1j * phase_tilts) * field  # Apply phase tilt due to any lateral mislignment
        field = fftshift(ifft2(ifftshift(field))) # Converts k-space field back to real-space.
        field = torch.exp(1j * (self.phase_masks + aberration)) * field # Apply phase mask and aberration

        # Propagate to output plane
        field = fftshift(fft2(ifftshift(field))) # Converts real-space field to k-space field.
        field = free_space_propagator_2 * field # Applys the transfer function of free-space.
        field = torch.exp(1j * phase_tilts_back) * field  # Reverse the phase tilt due to any lateral mislignment
        field = fftshift(ifft2(ifftshift(field)))# Converts k-space field back to real-space.
        return field

