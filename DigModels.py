"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Descroption: 
"""
from torch.fft import fft2, ifft2, fftshift, ifftshift
import torch
from torch import nn

class MPLCPhysical(nn.Module):
    
    def __init__(self, axial_pos : list[torch.Tensor], x_tilt : list[torch.Tensor], y_tilt : list[torch.Tensor], a_1 : list[torch.Tensor], a_2 : list[torch.Tensor],
                  Z_1 : torch.Tensor, Z_2 : torch.Tensor, phase_masks: list[torch.Tensor], output_pos : torch.Tensor, z_const : float,
                  k_Zs : torch.Tensor, As : torch.Tensor, Bs : torch.Tensor, num_planes: int) -> None:
        """This method initialises an MPLC object by passing in an initial set of parameters 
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
        self.num_planes = num_planes
        self.Z_1 = Z_1
        self.Z_2 = Z_2
        self.k_Zs = k_Zs
        self.As = As
        self.Bs = Bs
        
    def forward(self, field: torch.Tensor) -> torch.Tensor:
        """Forward propagates an input field through free space, through a laterally and axially
        displaced phase mask with an aberation and then through free space to an output plane."""
        for i in range(0, self.num_planes + 1): # +1 for the output plane
            phase_tilts = (self.As * torch.sin(self.x_tilt[i]) + self.Bs * torch.sin(self.y_tilt[i])) % (2 * torch.pi)
            field = fftshift(fft2(ifftshift(field))) # Converts real-space field to k-space field.
            # Assume the input plane is at x,y,z = 0,0,0
            if i == 0:
                free_space_propagator = torch.exp(1j * self.k_Zs * (self.axial_pos[0]))
                field = free_space_propagator * field  # Applys the transfer function of free-space.
            else:
                free_space_propagator = torch.exp(1j * self.k_Zs * (self.axial_pos[i] - self.axial_pos[i-1]))
                phase_tilts_back = (self.As * torch.sin(-self.x_tilt[i-1]) + self.Bs * torch.sin(-self.y_tilt[i-1])) % (2 * torch.pi)
                field = free_space_propagator * field  # Applys the transfer function of free-space.
                field = torch.exp(1j * phase_tilts_back) * field  # Reverse the phase tilt due to any lateral mislignment
                
            field = torch.exp(1j * phase_tilts) * field  # Apply phase tilt due to any lateral mislignment
            field = fftshift(ifft2(ifftshift(field))) # Converts k-space field back to real-space.
            # Last plane is the output plane so does not have a phase mask.
            if i != self.num_planes:
                aberration = ((self.a_1[i] * self.Z_1 + self.a_2[i] * self.Z_2) * self.z_const) % (2 * torch.pi)
                field = torch.exp(1j * (self.phase_masks[i] + aberration)) * field # Apply phase mask and aberration
        return field

class MPLC(nn.Module):
    
    def __init__(self, axial_pos : list[torch.Tensor], x_tilt : list[torch.Tensor], y_tilt : list[torch.Tensor], a_1 : list[torch.Tensor], a_2 : list[torch.Tensor],
                  Z_1 : torch.Tensor, Z_2 : torch.Tensor, phase_masks: list[torch.Tensor], output_pos : torch.Tensor, z_const : float,
                  k_Zs : torch.Tensor, As : torch.Tensor, Bs : torch.Tensor, num_planes: int) -> None:
        """This method initialises an MPLC object by passing in an initial set of parameters 
        and a phase mask to be displayed on the modulator"""
        super().__init__()
        # Define MPLC parameters: axial, lateral positions and aberration coefficients.
        self.x_tilt = x_tilt
        self.y_tilt = y_tilt
        self.axial_pos = axial_pos
        self.a_1 = a_1
        self.a_2 = a_2

        self.phase_masks = nn.Parameter(phase_masks)
        self.output_pos = output_pos
        self.z_const = z_const
        self.num_planes = num_planes
        self.Z_1 = Z_1
        self.Z_2 = Z_2
        self.k_Zs = k_Zs
        self.As = As
        self.Bs = Bs
        
    def forward(self, field: torch.Tensor) -> torch.Tensor:
        """Forward propagates an input field through free space, through a laterally and axially
        displaced phase mask with an aberation and then through free space to an output plane."""
        for i in range(0, self.num_planes + 1): # +1 for the output plane
            phase_tilts = (self.As * torch.sin(self.x_tilt[i]) + self.Bs * torch.sin(self.y_tilt[i])) % (2 * torch.pi)
            field = fftshift(fft2(ifftshift(field))) # Converts real-space field to k-space field.
            # Assume the input plane is at x,y,z = 0,0,0
            if i == 0:
                free_space_propagator = torch.exp(1j * self.k_Zs * (self.axial_pos[0]))
                field = free_space_propagator * field  # Applys the transfer function of free-space.
            else:
                free_space_propagator = torch.exp(1j * self.k_Zs * (self.axial_pos[i] - self.axial_pos[i-1]))
                phase_tilts_back = (self.As * torch.sin(-self.x_tilt[i-1]) + self.Bs * torch.sin(-self.y_tilt[i-1])) % (2 * torch.pi)
                field = free_space_propagator * field  # Applys the transfer function of free-space.
                field = torch.exp(1j * phase_tilts_back) * field  # Reverse the phase tilt due to any lateral mislignment
                
            field = torch.exp(1j * phase_tilts) * field  # Apply phase tilt due to any lateral mislignment
            field = fftshift(ifft2(ifftshift(field))) # Converts k-space field back to real-space.
            # Last plane is the output plane so does not have a phase mask.
            if i != self.num_planes:
                aberration = ((self.a_1[i] * self.Z_1 + self.a_2[i] * self.Z_2) * self.z_const) % (2 * torch.pi)
                field = torch.exp(1j * (self.phase_masks[i] + aberration)) * field # Apply phase mask and aberration
        return field
    
def transfer_physical_params(recieve_model, transfer_model):
    """Transfer the models learned physical parameters to the phase mask learning model."""
    device = next(transfer_model.parameters()).device
    a_1s = torch.empty(0).to(device)
    a_2s = torch.empty(0).to(device)
    axial_poses = torch.empty(0).to(device)
    x_tilts = torch.empty(0).to(device)
    y_tilts = torch.empty(0).to(device)
    for name, param in transfer_model.named_parameters():
        if "a_1" in name:
            a_1s = torch.cat((a_1s, param.detach()), dim=0)
        elif "a_2" in name:
            a_2s = torch.cat((a_2s, param.detach()), dim=0)
        elif "axial_pos" in name:
            axial_poses = torch.cat((axial_poses, param.detach()), dim=0)
        elif "x_tilt" in name:
            x_tilts = torch.cat((x_tilts, param.detach()), dim=0)
        elif "y_tilt" in name:
            y_tilts = torch.cat((y_tilts, param.detach()), dim=0)
        else:
            print("This code shouldnt execute")

    recieve_model.a_1 = a_1s
    recieve_model.a_2 = a_2s
    recieve_model.axial_pos = axial_poses
    recieve_model.x_tilt = x_tilts
    recieve_model.y_tilt = y_tilts