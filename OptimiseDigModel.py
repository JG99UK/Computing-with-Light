"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Descroption: 
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import time
import DigModels
import PhaseMasks
import LossFunctions
import DisplayFunctions
import InputFields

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

def train_model(epochs, in_field, real_model, guess_model, optimizer):
    """
    This function trains the guess model to match the output of the real model over a number of epochs.
    epochs : int
        The number of epochs to train the model for.
    in_field : torch.Tensor
        The input field to be propagated through both models.
    real_model : DigModels.MPLC
        The real MPLC model with known parameters.
    guess_model : DigModels.MPLC
        The guess MPLC model with parameters to be optimised.
    optimizer : torch.optim
        The optimizer used to update the parameters of the guess model.
    
    return : list
        A list of loss values recorded at each epoch.
    """
    epoch_counts = []
    loss_values = []
    guess_model.train()

    for epoch in range(epochs):
        guess_out = guess_model(in_field)
        real_out = real_model(in_field)
        loss = LossFunctions.loss_fn(real_out, guess_out)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step() 
        epoch_counts.append(epoch)
        loss_values.append(loss.detach().cpu().numpy())
        if epoch % 10 == 0:
            print(f"Epoch: {epoch} | Train Loss: {loss}")
    return loss_values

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
    x, y = xy_coordinate_grids(P, PIX_SPACING)
    phase_mask_func = PhaseMasks.FresnelLens(lens_focal_len, K, lens_center_x_shift, lens_center_y_shift).phase
    phase_mask = phase_mask_func(x, y).unsqueeze(0)
    return phase_mask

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


#check to see if a GPU is availiable to use, if not a CPU is used
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

torch.manual_seed(100)

# Units
um = 1e-6

# HYPERPARAMETERS
P = 500                                               # Number of pixels on a side of a square MPLC plane.
PIX_SPACING = 5 * um                                  # Pixel spacing (m). if PIX_SPACING = 5um and P = 500, the total grid size is 2500um x 2500um.
NUM_PLANES = 1                                        # Number of planes in the MPLC.
EPOCHS = 100                                          # Number of EPOCHS.
K = 1e7                                               # Wavenumber of input light (m^-1).
OUTPUT_POS = 0.1                                      # Position in meters of output plane of model
NUM_MASKS = 300                                       # The number of phase masks on each plane used to train the model.
Z_CONST = 1e7                                         # The number that the zernike modes are multiplied by when producing aberrations to make them a noticable effect.
lr_xy, lr_z, lr_ab = 0.0000, 0.00005, 0.0000
x_range = y_range = (-300*um, 300*um)
focal_len_range = (0.08, 0.12)
tilt_error = (shift_to_tilt_angle(-0.00, K, P, PIX_SPACING), shift_to_tilt_angle(0.00, K, P, PIX_SPACING))
axial_error = (-0.001, 0.001)
ab_error = (-0.0, 0.0)
real_tilts = 0.0
real_abs = 0.5
gauss_std = 200 * um

#check to see if a GPU is availiable to use, if not a CPU is used
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

torch.manual_seed(100)

# Generate both sets of model parameters.
x, y = xy_coordinate_grids(P, PIX_SPACING)
kx, ky = kxky_coordinate_grids(P, PIX_SPACING)
real_tilt_x, real_tilt_y, real_axial, real_a_1, real_a_2 = ([] for i in range(5))
guess_tilt_x, guess_tilt_y, guess_axial, guess_a_1, guess_a_2 = ([] for i in range(5))
for i in range(NUM_PLANES):
    real_axial_pos =  (OUTPUT_POS - OUTPUT_POS / 10) / NUM_PLANES * (i + 1)
    real_tilt_x.append(torch.tensor([real_tilts]).to(device))
    real_tilt_y.append(torch.tensor([real_tilts]).to(device))
    real_axial.append(torch.tensor([real_axial_pos]).to(device))
    real_a_1.append(torch.tensor([real_abs]).to(device))
    real_a_2.append(torch.tensor([real_abs]).to(device))
    guess_tilt_x.append(torch.tensor([real_tilts + (tilt_error[0] - tilt_error[1]) * torch.rand(1,1) + tilt_error[1]]).to(device))
    guess_tilt_y.append(torch.tensor([real_tilts + (tilt_error[0] - tilt_error[1]) * torch.rand(1,1) + tilt_error[1]]).to(device))
    guess_axial.append(torch.tensor([real_axial_pos + (axial_error[0] - axial_error[1]) * torch.rand(1,1) + axial_error[1]]).to(device))
    guess_a_1.append(torch.tensor([real_abs + (ab_error[0] - ab_error[1]) * torch.rand(1,1) + ab_error[1]]).to(device))
    guess_a_2.append(torch.tensor([real_abs + (ab_error[0] - ab_error[1]) * torch.rand(1,1) + ab_error[1]]).to(device))

print("Names of Parameters being Optimised: x_tilt, y_tilt, axial_pos, a_1, a_2")
print("Real Model Parameters:", real_tilt_x, real_tilt_y, real_axial, real_a_1, real_a_2)
print("Initial Guess Model Parameters:", guess_tilt_x, guess_tilt_y, guess_axial, guess_a_1, guess_a_2)

# Generate set of phase masks for each plane.
phase_masks_list = []
for i in range(NUM_PLANES):
    phase_masks = torch.empty(0, P, P)
    for i in range(NUM_MASKS):
        phase_mask = gen_random_fresnel_mask(focal_len_range, x_range, y_range, P, PIX_SPACING, K)
        phase_masks = torch.cat((phase_masks, phase_mask), dim=0)
    phase_masks = phase_masks.to(device)
    phase_masks_list.append(phase_masks)

# Generate input field
gauss_func = InputFields.Gaussian(gauss_std).gaussian
in_field = gauss_func(x, y).to(device)

# Generate two zernike modes for representing aberrations.
z_1_func = PhaseMasks.ZernikeMode(2, 2).phase
z_2_func = PhaseMasks.ZernikeMode(-2, 2).phase
z_1 = z_1_func(x, y).to(device) 
z_2 = z_2_func(x, y).to(device) 

# Calculate other tensors needed for the model.
k_Zs = torch.sqrt(K ** 2 - kx ** 2 - ky ** 2).to(device)
As, Bs = (K * x).to(device), (K * y).to(device)

# Define models and optimizer.
real_model = DigModels.MPLC(real_axial, real_tilt_x, real_tilt_y, real_a_1, real_a_2, z_1, z_2, phase_masks_list, OUTPUT_POS, Z_CONST, k_Zs, As, Bs, NUM_PLANES).to(device)
guess_model = DigModels.MPLC(guess_axial, guess_tilt_x, guess_tilt_y, guess_a_1, guess_a_2, z_1, z_2, phase_masks_list, OUTPUT_POS, Z_CONST, k_Zs, As, Bs, NUM_PLANES).to(device)
optimizer = torch.optim.Adam([
    {'params': guess_model.x_tilt, 'lr': lr_xy},
    {'params': guess_model.y_tilt, 'lr': lr_xy},
    {'params': guess_model.axial_pos, 'lr': lr_z},
    {'params': guess_model.a_1, 'lr': lr_ab},
    {'params': guess_model.a_2, 'lr': lr_ab}
])

# Display initial fields and phase masks
DisplayFunctions.display_field(in_field, "Input Field")
DisplayFunctions.display_field(real_model(in_field)[0], "Output of Real Model")
DisplayFunctions.display_field(guess_model(in_field)[0], "Output of Initial Guess Model")
DisplayFunctions.display_ten_phase_masks(phase_masks_list[0])

# Over a number of epochs, train the guess model to match the real model.
start = time.perf_counter()
loss_values = train_model(EPOCHS, in_field, real_model, guess_model, optimizer)       
stop = time.perf_counter()
print("Training took:", stop - start, "seconds")

# Display final results
DisplayFunctions.display_parameter_comparison(guess_model, real_model)
DisplayFunctions.display_field(guess_model(in_field)[0], "Output of Trained Guess Model")
DisplayFunctions.display_loss_curve(loss_values)
plt.show()