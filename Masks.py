"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Descroption: 
"""
import torch
import math
import Functional

class ZernikeMode:
    def __init__(self, m, n):
        self.m = m
        self.n = n
    def phase(self, x, y):
        """This function calculates the phase profile of a Zernike mode with radial order n and azimuthal order m"""
        if self.m >= 0:
            radial = self.radial(x, y)
            phase = radial * torch.cos(abs(self.m) * torch.arctan2(y, x))
        else:
            radial = self.radial(x, y)
            phase = radial * torch.sin(abs(self.m) * torch.arctan2(y, x))
        return phase
    def radial(self, x, y):
        """This function calculates the radial component of a Zernike mode with radial order n and azimuthal order m"""
        tot = 0
        for k in range(0, (self.n - abs(self.m)) // 2 + 1):
            numerator = (-1)**k * math.factorial(self.n - k) * (x**2 + y**2)**(0.5 * self.n - k)
            denominator = math.factorial(k) * math.factorial(((self.n + abs(self.m)) // 2) - k) * math.factorial(((self.n - abs(self.m)) // 2) - k)
            tot += numerator / denominator
        return tot
    
class FresnelLens:
    def __init__(self, focal_len, k, shift_x, shift_y,):
        self.focal_len = focal_len
        self.k = k 
        self.shift_x = shift_x
        self.shift_y = shift_y 
    def phase(self, x, y):
        """This function calculates the phase profile of a Fresnel lens with focal length focal_len
        and wavenumber k, shifted laterally by shift_x and shift_y"""
        x = x + self.shift_x
        y = y + self.shift_y 
        return (self.k * (self.focal_len - (x**2 + y**2 + self.focal_len**2)**0.5)) % (2 * torch.pi)

class PhaseTilt:
    def __init__(self, k, angle_x, angle_y):
        self.k = k 
        self.angle_x = angle_x
        self.angle_y = angle_y
    def phase(self, x, y):
        """This function calculates the phase profile of a phase tilt with wavenumber k
        and tilt angles angle_x and angle_y"""
        return (self.k * (x * torch.sin(self.angle_x) + y * torch.sin(self.angle_y))) % (2 * torch.pi)
    
class RandomNoiseGenerator:
    def __init__(self, std, shape):
        self.shape = shape
        self.std = std
    def gen_noise(self):
        means = torch.zeros(self.shape)
        stds = torch.ones(self.shape) * self.std
        return torch.normal(means, stds)
    
def random_phase_masks(num_planes: int, P: int):
    """Generates random phase masks for each plane."""
    phase_masks = torch.empty(0, P, P)
    for i in range(num_planes):
        phase_mask = torch.rand((P, P)).unsqueeze(0)
        phase_masks = torch.cat((phase_masks, phase_mask), dim=0)
    return phase_masks

def gen_random_fresnel_mask(focal_len_range, x_range, y_range, P, PIX_SPACING, K):
    """
    This function generates a Fresnel lens phase mask with a random focal length and center
    position chosen from within the input ranges.
    focal_len_range : tuple
        The range of focal lengths the lens can have in m.
    x_range : tuple
        The range of x center positions the lens can have in m.
    y_range : tuple
        The range of y center positions the lens can have in m.
    P : int
        The side length of the grid dimension in pixels
    PIX_SPACING : float
        The pixel spacing of the grid in m.
    K : float
        The wavenumber of the field in m^-1.
    
    return : torch.Tensor
        A phase mask tensor of shape (1, P, P).
    """
    lens_focal_len = (focal_len_range[0] - focal_len_range[1]) * torch.rand(1,1) + focal_len_range[1]
    lens_center_x_shift = (x_range[0] - x_range[1]) * torch.rand(1,1) + x_range[1]
    lens_center_y_shift = (y_range[0] - y_range[1]) * torch.rand(1,1) + y_range[1]
    x, y = Functional.xy_coordinate_grids(P, PIX_SPACING)
    phase_mask_func = FresnelLens(lens_focal_len, K, lens_center_x_shift, lens_center_y_shift).phase
    phase_mask = phase_mask_func(x, y).unsqueeze(0)
    return phase_mask

def gen_random_tilt_mask(angle_x_range, angle_y_range, P, PIX_SPACING, K):
    """
    This function generates a linear phase ramp mask with a random tilt angle in both x and y.
    angle_x_range : tuple
        The range of tilt angles the phase ramp can have in radians in the x direction.
    angle_y_range : tuple
        The range of tilt angles the phase ramp can have in radians in the y direction.
    P : int
        The side length of the grid dimension in pixels
    PIX_SPACING : float
        The pixel spacing of the grid in m.
    K : float
        The wavenumber of the field in m^-1.
    
    return : torch.Tensor
        A phase mask tensor of shape (1, P, P).
    """
    angle_x = (angle_x_range[0] - angle_x_range[1]) * torch.rand(1,1) + angle_x_range[1]
    angle_y = (angle_y_range[0] - angle_y_range[1]) * torch.rand(1,1) + angle_y_range[1]
    x, y = Functional.xy_coordinate_grids(P, PIX_SPACING)
    phase_mask_func = PhaseTilt(K, angle_x, angle_y).phase
    phase_mask = phase_mask_func(x, y).unsqueeze(0)
    return phase_mask

def gen_fresnel_mask_sets(num_planes, num_masks, focal_len_range, x_range, y_range, P, pix_spacing, K):
    phase_masks_list = torch.empty(0, num_masks, P, P)
    for i in range(num_planes):
        phase_masks = torch.empty(0, P, P)
        for i in range(num_masks):
            phase_mask = gen_random_fresnel_mask(focal_len_range, x_range, y_range, P, pix_spacing, K)
            phase_masks = torch.cat((phase_masks, phase_mask), dim=0)
        phase_masks = phase_masks.unsqueeze(0)
        phase_masks_list = torch.cat((phase_masks_list, phase_masks), dim=0)
    return phase_masks_list