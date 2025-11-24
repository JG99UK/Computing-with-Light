"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Descroption: 
"""
from torch.fft import fft2, ifft2, fftshift, ifftshift
import torch
import Functional  
from scipy import io
import matplotlib.pyplot as plt
from scipy import linalg

def gen_gauss(gauss_std, gauss_offset, P, pix_spacing):
    # Apply offset to centre
    X, Y = Functional.xy_coordinate_grids(P, pix_spacing)
    X = X + gauss_offset[0]
    Y = Y + gauss_offset[1]
    # Makes a grid containing the radial coordinates of each pixel.
    R = (X**2 + Y**2)**0.5
    gaus = (1 / (gauss_std * (2 * torch.pi)**0.5)) * torch.exp(- R**2 / (2 * gauss_std**2))
    complex_gaus = gaus + 0j
    norm_complex_gaus = Functional.normalise(complex_gaus)
    return norm_complex_gaus
    
# Generate target output fields for phase designer.
def gen_gaussian_output_set(n, std, pix_width, pix_spacing):
    gauss_output_set = torch.empty(n, pix_width, pix_width, dtype=torch.complex64)
    y_offset = 0
    x_offsets = torch.linspace(-pix_width//4, pix_width//4, n) * pix_spacing
    for i in range(n):
        gauss = gen_gauss(std, (x_offsets[i], y_offset), pix_width, pix_spacing)
        gauss_output_set[i] = gauss
    return gauss_output_set

# ### Make this object oriented
def gen_speckle_input_set(P, N) -> torch.Tensor:
    """This function generates a set of N orthogonal speckle modes from the input fiber modes. 
    Each speckle mode is a complex weighted sum of all the fiber modes.
    """
    torch.manual_seed(100)
    mat_data = io.loadmat('speckle_modes/Modes.mat')
    tensor_data = torch.tensor(mat_data["F2"])
    fiber_modes = torch.transpose(tensor_data, 0, 2)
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

class Field:
    def __init__(self, field, pix_width, pix_spacing, wave_number, device, z=0, x_tilt=0, y_tilt=0):
        self.pix_width = pix_width
        self.pix_spacing = pix_spacing
        self.wave_number = wave_number
        self.device = device
        self.field = field
        self.z = z
        self.x_tilt = x_tilt
        self.y_tilt = y_tilt
        x_grid, y_grid = Functional.xy_coordinate_grids(pix_width, pix_spacing)
        self.x_grid, self.y_grid = x_grid.to(device), y_grid.to(device)
        kx_grid, ky_grid = Functional.kxky_coordinate_grids(pix_width, pix_spacing)
        self.kx_grid, self.ky_grid = kx_grid.to(device), ky_grid.to(device) 
        self.kz_grid = torch.sqrt(wave_number**2 - self.kx_grid**2 - self.ky_grid ** 2).to(device)

    def gen_linear_phase_ramp(self, angle_x, angle_y):
        return (self.wave_number * (self.x_grid * torch.sin(angle_x) + self.y_grid * torch.sin(angle_y))) % (2 * torch.pi)
    
    def propagate(self, new_x_tilt, new_y_tilt, new_z):
        phase_tilts = self.gen_linear_phase_ramp(new_x_tilt - self.x_tilt, new_y_tilt - self.y_tilt)

        field = fftshift(fft2(ifftshift(self.field))) # Converts real-space field to k-space field.
        field = torch.exp(1j * self.kz_grid * abs(new_z - self.z)) * field  # Applys the transfer function of free-space.
        field = torch.exp(1j * phase_tilts) * field  # Align field to where the plane is offset laterally.
        field = fftshift(ifft2(ifftshift(field))) # Converts k-space field back to real-space.

        return Field(field, self.pix_width, self.pix_spacing, self.wave_number, self.device, z=new_z, x_tilt=new_x_tilt, y_tilt=new_y_tilt)

    def mask_phases(self, phase_masks):
        field = torch.exp(1j * (phase_masks)) * self.field # Apply phase mask and aberration
        return Field(field, self.pix_width, self.pix_spacing, self.wave_number, self.device, self.z, self.x_tilt, self.y_tilt)