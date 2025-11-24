"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Description: 
"""
import torch
from torch import nn
import Functional
import Masks

class Element(nn.Module):
    def __init__(self, pix_width, pix_spacing, axial_pos, x_tilt, y_tilt):
        super().__init__()
        self.pix_width = pix_width
        self.pix_spacing = pix_spacing
        self.x_tilt = x_tilt
        self.y_tilt = y_tilt
        self.axial_pos = axial_pos

    def forward(self, field):
        field = field.propagate(self.x_tilt, self.y_tilt, self.axial_pos)
        return field

class PhasePlane(Element):
    def __init__(self, pix_width, pix_spacing, axial_pos, x_tilt, y_tilt, a_1, a_2, z_const, phase_masks, device):
        super().__init__(pix_width, pix_spacing, axial_pos, x_tilt, y_tilt)
        self.a_1 = a_1
        self.a_2 = a_2
        self.phase_masks = phase_masks.to(device)
        self.z_const = z_const
        x_grid, y_grid = Functional.xy_coordinate_grids(pix_width, pix_spacing)
        self.x_grid, self.y_grid = x_grid.to(device), y_grid.to(device)
        kx_grid, ky_grid = Functional.kxky_coordinate_grids(pix_width, pix_spacing)
        self.kx_grid, self.ky_grid = kx_grid.to(device), ky_grid.to(device)
        self.z_1 = Masks.ZernikeMode(2, 2).phase(self.x_grid, self.y_grid).to(device)
        self.z_2 = Masks.ZernikeMode(-2, 2).phase(self.x_grid, self.y_grid).to(device)

    def gen_aberration(self):
        aberration = ((self.a_1 * self.z_1 + self.a_2 * self.z_2) * self.z_const) % (2 * torch.pi)
        return aberration
    
    def forward(self, field):
        aberration = self.gen_aberration()
        combined_phase_mask = self.phase_masks + aberration
        field = field.propagate(self.x_tilt, self.y_tilt, self.axial_pos)
        field = field.mask_phases(combined_phase_mask)
        return field

class PhysParamPlane(Element):
    def __init__(self, pix_width, pix_spacing, axial_pos, x_tilt, y_tilt):
        super().__init__(pix_width, pix_spacing, axial_pos, x_tilt, y_tilt)
        self.x_tilt = nn.Parameter(x_tilt)
        self.y_tilt = nn.Parameter(y_tilt)
        self.axial_pos = nn.Parameter(axial_pos)
    
class Mirror(Element):
    def __init__(self, pix_width, pix_spacing, axial_pos, x_tilt, y_tilt, mirror_tilt_x, mirror_tilt_y, device):
        super().__init__(pix_width, pix_spacing, axial_pos, x_tilt, y_tilt)
        self.mirror_tilt_x = mirror_tilt_x
        self.mirror_tilt_y = mirror_tilt_y
        x_grid, y_grid = Functional.xy_coordinate_grids(pix_width, pix_spacing)
        self.x_grid, self.y_grid = x_grid.to(device), y_grid.to(device)

    def gen_mirror_mask(self, wave_number):
        return (wave_number * (self.x_grid * torch.sin(self.mirror_tilt_x) + self.y_grid * torch.sin(self.mirror_tilt_y))) % (2 * torch.pi)

    def forward(self, field):
        mirror_mask = self.gen_mirror_mask(field.wave_number)
        field = field.propagate(self.x_tilt, self.y_tilt, self.axial_pos)
        field = field.mask_phases(mirror_mask)
        return field
    
class ParamMirror(Mirror):
    def __init__(self, pix_width, pix_spacing, axial_pos, x_tilt, y_tilt, mirror_tilt_x, mirror_tilt_y, device):
        super().__init__(pix_width, pix_spacing, axial_pos, x_tilt, y_tilt, mirror_tilt_x, mirror_tilt_y, device)
        self.x_tilt = nn.Parameter(x_tilt)
        self.y_tilt = nn.Parameter(y_tilt)
        self.axial_pos = nn.Parameter(axial_pos)
        self.mirror_tilt_x = nn.Parameter(mirror_tilt_x)
        self.mirror_tilt_y = nn.Parameter(mirror_tilt_y)

class PhysParamPhasePlane(PhasePlane):
    def __init__(self, pix_width, pix_spacing, axial_pos, x_tilt, y_tilt, a_1, a_2, z_const, phase_masks, device):
        super().__init__(pix_width, pix_spacing, axial_pos, x_tilt, y_tilt, a_1, a_2, z_const, phase_masks, device)
        self.x_tilt = nn.Parameter(x_tilt)
        self.y_tilt = nn.Parameter(y_tilt)
        self.axial_pos = nn.Parameter(axial_pos)
        self.a_1 = nn.Parameter(a_1)
        self.a_2 = nn.Parameter(a_2)
    
class PhaseParamPhasePlane(PhasePlane):
    def __init__(self, pix_width, pix_spacing, axial_pos, x_tilt, y_tilt, a_1, a_2, z_const, phase_masks, device):
        super().__init__(pix_width, pix_spacing, axial_pos, x_tilt, y_tilt, a_1, a_2, z_const, phase_masks, device)
        self.phase_masks = nn.Parameter(phase_masks)

class System(nn.Module):
    def __init__(self, planes) -> None:
        super().__init__()
        self.planes = nn.ModuleList(planes)

    def forward(self, field):
        for plane in self.planes:
            field = plane(field)
        return field

def transfer_phase_masks(transfer_from: System, transfer_to: System):
    """Transfers learned phase masks from phase designer to real model."""
    for i, from_plane in enumerate(transfer_from.planes):
        if isinstance(transfer_to.planes[i], (PhasePlane, PhaseParamPhasePlane)):
            transfer_to.planes[i].phase_masks = from_plane.phase_masks

def transfer_physical_params(transfer_from: System, transfer_to: System):
    """Transfers learned physical parameters from guess model to phase designer."""
    for i, from_plane in enumerate(transfer_from.planes):
        if isinstance(transfer_to.planes[i], (Element, PhysParamPlane)):
            transfer_to.planes[i].axial_pos = from_plane.axial_pos
            transfer_to.planes[i].x_tilt = from_plane.x_tilt
            transfer_to.planes[i].y_tilt = from_plane.y_tilt
        if isinstance(transfer_to.planes[i], (PhasePlane, PhaseParamPhasePlane)):
            transfer_to.planes[i].a_1 = from_plane.a_1
            transfer_to.planes[i].a_2 = from_plane.a_2
        if isinstance(transfer_to.planes[i], (ParamMirror, Mirror)):
            transfer_to.planes[i].mirror_tilt_x = from_plane.mirror_tilt_x
            transfer_to.planes[i].mirror_tilt_y = from_plane.mirror_tilt_y
        
def find_learning_rates(model, lr_xy, lr_z, lr_ab, lr_mirror): ###FIX THIS
    learning_rates = []
    for name, param in model.named_parameters():
        if name.endswith("x_tilt") or name.endswith("y_tilt"):
            lr = lr_xy
        elif name.endswith("axial_pos"):
            lr = lr_z
        elif name.endswith("a_1") or name.endswith("a_2"):
            lr = lr_ab
        elif name.endswith("mirror_tilt_x") or name.endswith("mirror_tilt_y"):
            lr = lr_mirror
        else:
            raise AttributeError("Unrecognised model attribute")
        learning_rates.append({'params': param, 'lr': lr})
    return learning_rates