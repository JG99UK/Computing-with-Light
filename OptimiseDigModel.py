"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Descroption: 
"""

import torch
import matplotlib.pyplot as plt
import time
import DigModels
import PhaseMasks
import LossFunctions
import DisplayFunctions
import InputFields

def xy_coordinate_grids(P, PIX_SPACING) -> torch.Tensor:
    ys = torch.arange(-P // 2 + 0.5, P // 2) * PIX_SPACING
    xs = torch.arange(-P // 2 + 0.5, P // 2) * PIX_SPACING
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    return x, y

def kxky_coordinate_grids(P, PIX_SPACING) -> torch.Tensor:
    kys = (torch.arange(-P // 2 + 0.5, P // 2) / (P * PIX_SPACING)) * 2 * torch.pi
    kxs = (torch.arange(-P // 2 + 0.5, P // 2) / (P * PIX_SPACING)) * 2 * torch.pi
    ky, kx = torch.meshgrid(kys, kxs, indexing="ij")
    return kx, ky

#check to see if a GPU is availiable to use, if not a CPU is used
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

torch.manual_seed(100)

# Global Constants
um = 1e-6
P = 500                                               # Number of pixels on a side of a square MPLC plane.
PIX_SPACING = 5 * um                                  # Pixel spacing (m).
NUM_PLANES = 3                                        # Number of planes in the MPLC.
EPOCHS = 10                                            # Number of EPOCHS.
K = 1e7                                               # Wavenumber of input light (m^-1).
OUTPUT_POS = 0.1                                      # Position in meters of output plane of model
NUM_MASKS = 100                                      # The number of phase masks on each plane used to train the model.
Z_CONST = 1e7                                         # The number that the zernike modes are multiplied by when producing aberrations to make them a noticable effect.

x, y = xy_coordinate_grids(P, PIX_SPACING)
kx, ky = kxky_coordinate_grids(P, PIX_SPACING)

# Learning rates for different parameters
lr_xy, lr_z, lr_ab = 0.0005, 0.0001, 0.0001

# Ranges for randomly generating phase masks
x_range = y_range = (-200*um, 200*um)
focal_len_range = (0.08, 0.12)

tilt_error = (-0.001, 0.001)
axial_error = (-0.001, 0.001)
ab_error = (-0.5, 0.5)

real_tilts = 0.0
real_abs = 0.5

gauss_std = 50 * um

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
        lens_focal_len = (focal_len_range[0] - focal_len_range[1]) * torch.rand(1,1) + focal_len_range[1]
        lens_center_x_shift = (x_range[0] - x_range[1]) * torch.rand(1,1) + x_range[1]
        lens_center_y_shift = (y_range[0] - y_range[1]) * torch.rand(1,1) + y_range[1]
        phase_mask_func = PhaseMasks.FresnelLens(lens_focal_len, K, lens_center_x_shift, lens_center_y_shift).phase
        phase_mask = phase_mask_func(x, y).unsqueeze(dim=0)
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

# Initialize real and guess models
real_model = DigModels.MPLC(real_axial, real_tilt_x, real_tilt_y, real_a_1, real_a_2, z_1, z_2, phase_masks_list, OUTPUT_POS, Z_CONST, k_Zs, As, Bs, NUM_PLANES).to(device)
guess_model = DigModels.MPLC(guess_axial, guess_tilt_x, guess_tilt_y, guess_a_1, guess_a_2, z_1, z_2, phase_masks_list, OUTPUT_POS, Z_CONST, k_Zs, As, Bs, NUM_PLANES).to(device)

optimizer = torch.optim.Adam([
    {'params': guess_model.x_tilt, 'lr': lr_xy},
    {'params': guess_model.y_tilt, 'lr': lr_xy},
    {'params': guess_model.axial_pos, 'lr': lr_z},
    {'params': guess_model.a_1, 'lr': lr_ab},
    {'params': guess_model.a_2, 'lr': lr_ab}
])

DisplayFunctions.display_field(in_field, "Input Field")
DisplayFunctions.display_field(real_model(in_field)[0], "Output of Real Model")
DisplayFunctions.display_field(guess_model(in_field)[0], "Output of Initial Guess Model")
DisplayFunctions.display_ten_phase_masks(phase_masks_list[0])

# Over a number of epochs, train the guess model to match the real model.
start = time.perf_counter()

epoch_counts = []
loss_values = []
guess_model.train()

for epoch in range(EPOCHS):
    guess_out = guess_model(in_field)
    real_out = real_model(in_field)
    loss = LossFunctions.loss_fn(real_out, guess_out)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step() 

    if epoch % 1 == 0:
        epoch_counts.append(epoch)
        loss_values.append(loss.detach().cpu().numpy())
        print(f"Epoch: {epoch} | Train Loss: {loss}")
        
stop = time.perf_counter()
print("Training took:", stop - start, "seconds")

# Retrieves a list of parameter data from the trainable model.
for guess_named_param, real_named_param in zip(guess_model.named_parameters(), real_model.named_parameters()):
    guess_name, guess_param = guess_named_param
    real_name, real_param = real_named_param
    if guess_param.requires_grad:
        print("Parameter:", guess_name, "| Difference to real model", abs(float(guess_param.data) - float(real_param.data)))

DisplayFunctions.display_field(guess_model(in_field)[0], "Output of Trained Guess Model")
DisplayFunctions.display_loss_curve(loss_values)
plt.show()