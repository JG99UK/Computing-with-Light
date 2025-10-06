import torch
import numpy as np

def xy_coordinate_grids(P, PIX_SPACING) -> torch.Tensor:
    """This function generates x and y coordinate grids for a given pixel grid size P and pixel spacing PIX_SPACING."""
    ys = torch.arange(-P // 2 + 0.5, P // 2) * PIX_SPACING
    xs = torch.arange(-P // 2 + 0.5, P // 2) * PIX_SPACING
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    return x, y

def kxky_coordinate_grids(P, PIX_SPACING) -> torch.Tensor:
    """This function generates kx and ky coordinate grids for a given pixel grid size P and pixel spacing PIX_SPACING."""
    kys = (torch.arange(-P // 2 + 0.5, P // 2) / (P * PIX_SPACING)) * 2 * torch.pi
    kxs = (torch.arange(-P // 2 + 0.5, P // 2) / (P * PIX_SPACING)) * 2 * torch.pi
    ky, kx = torch.meshgrid(kys, kxs, indexing="ij")
    return kx, ky

def normalise(tensor : torch.Tensor):
    """This function normalises an input tensor"""
    norm_tensor = tensor / (torch.sum(abs(tensor)**2))**0.5
    return norm_tensor

def shift_to_tilt_angle(shift, k, P, delta_L):
    """
    This function converts a lateral shift of the field relative to the optical axis to a corresponding tilt angle in forier space.
    
    shift : float
        The lateral shift of the field in m.
    k : float
        The wavenumber of the field in m^-1>
    P : int
        The side length of the grid dimension in pixels
    delta_L : float
        The pixel spacing of the grid in m.
         
    return : float
        The tilt angle in radians.
    """
    angle = np.arcsin(2 * np.pi * shift / (k * P * delta_L**2))
    return angle

def tilt_angle_to_shift(angle, k, P, delta_L):
    """
    This function converts a tilt angle in forier space to a corresponding lateral shift of the field relative to the optical axis.
    
    angle : float
        The tilt angle in radians.
    k : float
        The wavenumber of the field in m^-1>
    P : int
        The side length of the grid dimension in pixels
    delta_L : float
        The pixel spacing of the grid in m.
         
    return : float
        The lateral shift of the field in m.
    """
    shift = (k * P * delta_L**2 * np.sin(angle)) / (2 * np.pi)
    return shift