"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Descroption: 
"""
from torch.fft import fft2, ifft2, fftshift, ifftshift
import torch
from torch import nn
import DisplayFunctions as disp


class MPLC(nn.Module):
    def __init__(self, axial_pos : torch.Tensor, x_tilt : torch.Tensor, y_tilt : torch.Tensor, a_1 : torch.Tensor, a_2 : torch.Tensor,
                  Z_1 : torch.Tensor, Z_2 : torch.Tensor, phase_masks: torch.Tensor, z_const : float,
                  k_Zs : torch.Tensor, As : torch.Tensor, Bs : torch.Tensor, num_planes: int) -> None:
        super().__init__()
        self.x_tilt = x_tilt
        self.y_tilt = y_tilt
        self.axial_pos = axial_pos
        self.a_1 = a_1
        self.a_2 = a_2
        self.phase_masks = phase_masks
        self.z_const = z_const
        self.num_planes = num_planes
        self.Z_1 = Z_1
        self.Z_2 = Z_2
        self.k_Zs = k_Zs
        self.As = As
        self.Bs = Bs

    def prop_step(self, field, idx_from, idx_to):
        phase_tilts = (self.As * torch.sin(self.x_tilt[idx_to]) + self.Bs * torch.sin(self.y_tilt[idx_to])) % (2 * torch.pi)
        field = fftshift(fft2(ifftshift(field))) # Converts real-space field to k-space field.
        # Assume the input plane is at x,y,z = 0,0,0
        if idx_to == 0:
            free_space_propagator = torch.exp(1j * self.k_Zs * (self.axial_pos[0]))
            field = free_space_propagator * field  # Applys the transfer function of free-space.
        else:
            free_space_propagator = torch.exp(1j * self.k_Zs * (self.axial_pos[idx_to] - self.axial_pos[idx_from]))
            phase_tilts_back = (self.As * torch.sin(-self.x_tilt[idx_from]) + self.Bs * torch.sin(-self.y_tilt[idx_from])) % (2 * torch.pi)
            field = free_space_propagator * field  # Applys the transfer function of free-space.
            field = torch.exp(1j * phase_tilts_back) * field  # Reverse the phase tilt due to any lateral mislignment
            
        field = torch.exp(1j * phase_tilts) * field  # Apply phase tilt due to any lateral mislignment
        field = fftshift(ifft2(ifftshift(field))) # Converts k-space field back to real-space.
        # Last plane is the output plane so does not have a phase mask.
        if idx_to != self.num_planes:
            aberration = ((self.a_1[idx_to] * self.Z_1 + self.a_2[idx_to] * self.Z_2) * self.z_const) % (2 * torch.pi)
            field = torch.exp(1j * (self.phase_masks[idx_to] + aberration)) * field # Apply phase mask and aberration
        return field

    def forward(self, field):
        """Forward propagates an input field through free space, through a laterally and axially
        displaced phase mask with an aberation and then through free space to an output plane."""
        for i in range(0, self.num_planes + 1): # +1 for the output plane
            field = self.prop_step(field, i-1, i)
        return field
    
class MPLCPhysical(MPLC): 
    def __init__(self, axial_pos : torch.Tensor, x_tilt : torch.Tensor, y_tilt : torch.Tensor, a_1 : torch.Tensor, a_2 : torch.Tensor,
                  Z_1 : torch.Tensor, Z_2 : torch.Tensor, phase_masks: torch.Tensor, z_const : float,
                  k_Zs : torch.Tensor, As : torch.Tensor, Bs : torch.Tensor, num_planes: int) -> None:
        """This method initialises an MPLC object by passing in an initial set of parameters 
        and a phase mask to be displayed on the modulator"""
        super().__init__(axial_pos, x_tilt, y_tilt, a_1, a_2, Z_1, Z_2, phase_masks, z_const, k_Zs, As, Bs, num_planes)
        # Define MPLC parameters: axial, lateral positions and aberration coefficients.
        self.x_tilt = nn.Parameter(x_tilt)
        self.y_tilt = nn.Parameter(y_tilt)
        self.axial_pos = nn.Parameter(axial_pos)
        self.a_1 = nn.Parameter(a_1)
        self.a_2 = nn.Parameter(a_2)

class MPLCPhases(MPLC):
    def __init__(self, axial_pos : torch.Tensor, x_tilt : torch.Tensor, y_tilt : torch.Tensor, a_1 : torch.Tensor, a_2 : torch.Tensor,
                  Z_1 : torch.Tensor, Z_2 : torch.Tensor, phase_masks: torch.Tensor, z_const : float,
                  k_Zs : torch.Tensor, As : torch.Tensor, Bs : torch.Tensor, num_planes: int) -> None:
        """This method initialises an MPLC object by passing in an initial set of parameters 
        and a phase mask to be displayed on the modulator"""
        super().__init__(axial_pos, x_tilt, y_tilt, a_1, a_2, Z_1, Z_2, phase_masks, z_const, k_Zs, As, Bs, num_planes)
        self.phase_masks = nn.Parameter(phase_masks)
    
class BidirectionalMPLC(nn.Module):
    def __init__(self, axial_pos : torch.Tensor, x_tilt : torch.Tensor, y_tilt : torch.Tensor, a_1 : torch.Tensor, a_2 : torch.Tensor,
                  mirror_tilt_x : torch.Tensor, mirror_tilt_y : torch.Tensor,  Z_1 : torch.Tensor, Z_2 : torch.Tensor, phase_masks: torch.Tensor, z_const : float,
                  k_Zs : torch.Tensor, As : torch.Tensor, Bs : torch.Tensor, num_planes: int):
        super().__init__()
        self.x_tilt = x_tilt
        self.y_tilt = y_tilt
        self.axial_pos = axial_pos
        self.a_1 = a_1
        self.a_2 = a_2
        self.mirror_tilt_x = mirror_tilt_x
        self.mirror_tilt_y = mirror_tilt_y
        self.phase_masks = phase_masks
        self.z_const = z_const
        self.num_planes = num_planes
        self.Z_1 = Z_1
        self.Z_2 = Z_2
        self.k_Zs = k_Zs
        self.As = As
        self.Bs = Bs

    def prop_through_mask(self, index, field, direction):
        if direction == "backward":
            delta_z = self.axial_pos[index-1] - self.axial_pos[index]
        elif direction == "forward":
            delta_z = self.axial_pos[index] - self.axial_pos[index + 1]
        else:
            raise ValueError(str(direction)+" is not a valid direction")
        
        phase_tilts = (self.As * torch.sin(self.x_tilt[index]) + self.Bs * torch.sin(self.y_tilt[index])) % (2 * torch.pi)
        aberration = ((self.a_1[index] * self.Z_1 + self.a_2[index] * self.Z_2) * self.z_const) % (2 * torch.pi)
        free_space_propagator = torch.exp(1j * self.k_Zs * delta_z)
        phase_tilts_back = (self.As * torch.sin(-self.x_tilt[index]) + self.Bs * torch.sin(-self.y_tilt[index])) % (2 * torch.pi)

        field = torch.exp(1j * phase_tilts) * field  # Apply phase tilt due to any lateral mislignment
        field = fftshift(ifft2(ifftshift(field))) # Converts k-space field back to real-space.
        field = torch.exp(1j * (self.phase_masks[index] + aberration)) * field # Apply phase mask and aberration
        field = fftshift(fft2(ifftshift(field)))
        field = free_space_propagator * field  # Applys the transfer function of free-space.
        field = torch.exp(1j * phase_tilts_back) * field  # Reverse the phase tilt due to any lateral mislignment
        return field

    def forward(self, field, display_steps=False):
        # Propagate from input plane to first phase mask
        free_space_propagator = torch.exp(1j * self.k_Zs * (self.axial_pos[0]))      
        field = fftshift(fft2(ifftshift(field)))
        field = free_space_propagator * field  # Applys the transfer function of free-space.

        # Propagate through fist phase mask to the mirror.
        for i in range(self.num_planes):
            field = self.prop_through_mask(i, field, "forward")
            if display_steps:
                if field.ndim == 3:
                    disp_field = field[0]
                else: 
                    disp_field = field
                disp.display_tensor(abs(disp_field)**2, caption=f"Field after plane {i}")
        
        # Propagate through the mirror
        phase_tilts = (self.As * torch.sin(self.x_tilt[-1]) + self.Bs * torch.sin(self.y_tilt[-1])) % (2 * torch.pi)
        mirror_phase_mask = (self.As * torch.sin(self.mirror_tilt_x) + self.Bs * torch.sin(self.mirror_tilt_y)) % (2 * torch.pi)
        delta_z = self.axial_pos[-2] - self.axial_pos[-1]
        free_space_propagator = torch.exp(1j * self.k_Zs * delta_z)
        phase_tilts_back = (self.As * torch.sin(-self.x_tilt[-1]) + self.Bs * torch.sin(-self.y_tilt[-1])) % (2 * torch.pi)

        field = torch.exp(1j * phase_tilts) * field  # Apply phase tilt due to any lateral mislignment
        field = fftshift(ifft2(ifftshift(field))) # Converts k-space field back to real-space.
        field = torch.exp(1j * (mirror_phase_mask)) * field # Apply phase mask and aberration
        field = fftshift(fft2(ifftshift(field)))
        field = free_space_propagator * field  # Applys the transfer function of free-space.
        field = torch.exp(1j * phase_tilts_back) * field  # Reverse the phase tilt due to any lateral mislignment
        
        # Propagate through last phase mask back to the first mask.
        for i in range(self.num_planes - 1, -1, -1):
            field = self.prop_through_mask(i, field, "backward")
            if display_steps:
                if field.ndim == 3:
                    disp_field = field[0]
                else: 
                    disp_field = field
                disp.display_tensor(abs(disp_field)**2, caption=f"Field after plane {i}")

        # Propagate back to the input plane.
        phase_tilts = (self.As * torch.sin(self.x_tilt[0]) + self.Bs * torch.sin(self.y_tilt[0])) % (2 * torch.pi)
        aberration = ((self.a_1[0] * self.Z_1 + self.a_2[0] * self.Z_2) * self.z_const) % (2 * torch.pi)
        free_space_propagator = torch.exp(1j * self.k_Zs * self.axial_pos[0])
        phase_tilts_back = (self.As * torch.sin(-self.x_tilt[0]) + self.Bs * torch.sin(-self.y_tilt[0])) % (2 * torch.pi)

        field = torch.exp(1j * phase_tilts) * field  # Apply phase tilt due to any lateral mislignment
        field = fftshift(ifft2(ifftshift(field))) # Converts k-space field back to real-space.
        field = torch.exp(1j * (self.phase_masks[0] + aberration)) * field # Apply phase mask and aberration
        field = fftshift(fft2(ifftshift(field)))
        field = free_space_propagator * field  # Applys the transfer function of free-space.
        field = torch.exp(1j * phase_tilts_back) * field  # Reverse the phase tilt due to any lateral mislignment
        field = fftshift(ifft2(ifftshift(field))) # Converts k-space field back to real-space.
        return field


class PhysicalBiMPLC(BidirectionalMPLC):
    def __init__(self, axial_pos : torch.Tensor, x_tilt : torch.Tensor, y_tilt : torch.Tensor, a_1 : torch.Tensor, a_2 : torch.Tensor,
                  mirror_tilt_x : torch.Tensor, mirror_tilt_y : torch.Tensor,  Z_1 : torch.Tensor, Z_2 : torch.Tensor, phase_masks: torch.Tensor, z_const : float,
                  k_Zs : torch.Tensor, As : torch.Tensor, Bs : torch.Tensor, num_planes : int):
        super().__init__(axial_pos, x_tilt, y_tilt, a_1, a_2, mirror_tilt_x, mirror_tilt_y, Z_1, Z_2, phase_masks, z_const, k_Zs, As, Bs, num_planes)
        self.x_tilt = nn.Parameter(x_tilt)
        self.y_tilt = nn.Parameter(y_tilt)
        self.axial_pos = nn.Parameter(axial_pos)
        self.a_1 = nn.Parameter(a_1)
        self.a_2 = nn.Parameter(a_2)
        self.mirror_tilt_x = nn.Parameter(mirror_tilt_x)
        self.mirror_tilt_y = nn.Parameter(mirror_tilt_y)

class PhasesBiMPLC(BidirectionalMPLC):
    def __init__(self, axial_pos : torch.Tensor, x_tilt : torch.Tensor, y_tilt : torch.Tensor, a_1 : torch.Tensor, a_2 : torch.Tensor,
                  mirror_tilt_x : torch.Tensor, mirror_tilt_y : torch.Tensor,  Z_1 : torch.Tensor, Z_2 : torch.Tensor, phase_masks: torch.Tensor, z_const : float,
                  k_Zs : torch.Tensor, As : torch.Tensor, Bs : torch.Tensor, num_planes : int):
        """This method initialises an MPLC object by passing in an initial set of parameters 
        and a phase mask to be displayed on the modulator"""
        super().__init__(axial_pos, x_tilt, y_tilt, a_1, a_2, mirror_tilt_x, mirror_tilt_y, Z_1, Z_2, phase_masks, z_const, k_Zs, As, Bs, num_planes)
        self.phase_masks = nn.Parameter(phase_masks)

def transfer_phase_masks(phase_designer: MPLCPhases, real_model: MPLCPhysical):
    """Transfers learned phase masks from phase designer to real model."""
    parameters = [param.detach() for param in phase_designer.parameters()]
    real_model.phase_masks = parameters[0] # There is only one parameter for the phase mask model.

def transfer_physical_params(phase_designer: MPLCPhases, guess_model: MPLCPhysical):
    """Transfers learned physical parameters from guess model to phase designer."""
    phase_designer.axial_pos = guess_model.axial_pos
    phase_designer.x_tilt = guess_model.x_tilt
    phase_designer.y_tilt = guess_model.y_tilt
    phase_designer.a_1 = guess_model.a_1
    phase_designer.a_2 = guess_model.a_2

def transfer_bi_phase_masks(phase_designer: PhasesBiMPLC, real_model: PhysicalBiMPLC):
    """Transfers learned phase masks from phase designer to real model."""
    parameters = [param.detach() for param in phase_designer.parameters()]
    real_model.phase_masks = parameters[0] # There is only one parameter for the phase mask model.

def transfer_bi_physical_params(phase_designer: PhasesBiMPLC, guess_model: PhysicalBiMPLC):
    """Transfers learned physical parameters from guess model to phase designer."""
    phase_designer.axial_pos = guess_model.axial_pos
    phase_designer.x_tilt = guess_model.x_tilt
    phase_designer.y_tilt = guess_model.y_tilt
    phase_designer.a_1 = guess_model.a_1
    phase_designer.a_2 = guess_model.a_2
    phase_designer.mirror_tilt_x = guess_model.mirror_tilt_x
    phase_designer.mirror_tilt_y = guess_model.mirror_tilt_y