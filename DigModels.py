"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Descroption: 
"""

from torch.fft import fft2, ifft2, fftshift, ifftshift
import torch
from torch import nn

class MPLC(nn.Module):
    
    def __init__(self, axial_pos : list[torch.Tensor], x_tilt : list[torch.Tensor], y_tilt : list[torch.Tensor], a_1 : list[torch.Tensor], a_2 : list[torch.Tensor],
                  Z_1 : torch.Tensor, Z_2 : torch.Tensor, phase_masks: list[torch.Tensor], output_pos : torch.Tensor, z_const : float,
                  k_Zs : torch.Tensor, As : torch.Tensor, Bs : torch.Tensor, num_planes: int) -> None:
        """This method initialises a system object by passing in an initial phase tilt angle 
        and a phase mask to be displayed on the modulator"""
        super().__init__()
        # Define MPLC parameters: axial, lateral positions and aberration coefficients.
        self.x_tilt = nn.ParameterList(x_tilt)
        self.y_tilt = nn.ParameterList(y_tilt)
        self.axial_pos = nn.ParameterList(axial_pos)
        self.a_1 = nn.ParameterList(a_1)
        self.a_2 = nn.ParameterList(a_2)

        self.phase_masks = phase_masks
        self.output_pos = output_pos
        self.z_const = z_const
        self.num_planes = num_planes
        self.Z_1 = Z_1
        self.Z_2 = Z_2
        self.k_Zs = k_Zs
        self.As = As
        self.Bs = Bs
        
    def forward(self, field: torch.Tensor) -> torch.Tensor:
        """Forward propagates an input field through free space, through a laterally displaced 
        phase mask and then through free space to an output plane."""
        free_space_propagator = torch.exp(1j * self.k_Zs * (self.axial_pos[0]))
        aberration = ((self.a_1[0] * self.Z_1 + self.a_2[0] * self.Z_2) * self.z_const) % (2 * torch.pi)
        phase_tilts = (self.As * torch.sin(self.x_tilt[0]) + self.Bs * torch.sin(self.y_tilt[0])) % (2 * torch.pi)

        field = fftshift(fft2(ifftshift(field))) # Converts real-space field to k-space field.
        field = free_space_propagator * field  # Applys the transfer function of free-space.
        field = torch.exp(1j * phase_tilts) * field  # Apply phase tilt due to any lateral mislignment
        field = fftshift(ifft2(ifftshift(field))) # Converts k-space field back to real-space.
        field = torch.exp(1j * (self.phase_masks[0] + aberration)) * field # Apply phase mask and aberration

        for i in range(1, self.num_planes):
            free_space_propagator = torch.exp(1j * self.k_Zs * (self.axial_pos[i] - self.axial_pos[i-1]))
            aberration = ((self.a_1[i] * self.Z_1 + self.a_2[i] * self.Z_2) * self.z_const) % (2 * torch.pi)
            phase_tilts = (self.As * torch.sin(self.x_tilt[i]) + self.Bs * torch.sin(self.y_tilt[i])) % (2 * torch.pi)
            phase_tilts_back = (self.As * torch.sin(-self.x_tilt[i-1]) + self.Bs * torch.sin(-self.y_tilt[i-1])) % (2 * torch.pi)

            field = fftshift(fft2(ifftshift(field))) # Converts real-space field to k-space field.
            field = free_space_propagator * field  # Applys the transfer function of free-space.
            field = torch.exp(1j * phase_tilts_back) * field  # Reverse the phase tilt due to any lateral mislignment
            field = torch.exp(1j * phase_tilts) * field  # Apply phase tilt due to any lateral mislignment
            field = fftshift(ifft2(ifftshift(field))) # Converts k-space field back to real-space.
            field = torch.exp(1j * (self.phase_masks[i] + aberration)) * field # Apply phase mask and aberration

        free_space_propagator = torch.exp(1j * self.k_Zs * (self.output_pos - self.axial_pos[-1]))
        phase_tilts_back = (self.As * torch.sin(-self.x_tilt[-1]) + self.Bs * torch.sin(-self.y_tilt[-1])) % (2 * torch.pi)
        field = free_space_propagator * field # Applys the transfer function of free-space.
        field = torch.exp(1j * phase_tilts_back) * field  # Reverse the phase tilt due to any lateral mislignment
        field = fftshift(ifft2(ifftshift(field))) # Converts k-space field back to

        # free_space_propagator_1 = torch.exp(1j * self.k_Zs * self.axial_pos)
        # free_space_propagator_2 = torch.exp(1j * self.k_Zs * (self.output_pos - self.axial_pos))
        # aberration = ((self.a_1 * self.Z_1 + self.a_2 * self.Z_2) * self.z_const) % (2 * torch.pi)
        # phase_tilts = (self.As * torch.sin(self.x_tilt) + self.Bs * torch.sin(self.y_tilt)) % (2 * torch.pi)
        # phase_tilts_back = (self.As * torch.sin(-self.x_tilt) + self.Bs * torch.sin(-self.y_tilt)) % (2 * torch.pi)

        # # Propagate to first phase mask
        # field = fftshift(fft2(ifftshift(field))) # Converts real-space field to k-space field.
        # field = free_space_propagator_1 * field  # Applys the transfer function of free-space.
        # field = torch.exp(1j * phase_tilts) * field  # Apply phase tilt due to any lateral mislignment
        # field = fftshift(ifft2(ifftshift(field))) # Converts k-space field back to real-space.
        # field = torch.exp(1j * (self.phase_masks + aberration)) * field # Apply phase mask and aberration

        # # Propagate to output plane
        # field = fftshift(fft2(ifftshift(field))) # Converts real-space field to k-space field.
        # field = free_space_propagator_2 * field # Applys the transfer function of free-space.
        # field = torch.exp(1j * phase_tilts_back) * field  # Reverse the phase tilt due to any lateral mislignment
        # field = fftshift(ifft2(ifftshift(field)))# Converts k-space field back to real-space.
        return field



