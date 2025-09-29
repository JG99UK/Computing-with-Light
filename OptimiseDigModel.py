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
    ys = torch.arange(- P//2 + 0.5, P//2) * PIX_SPACING
    xs = torch.arange(- P//2 + 0.5, P//2) * PIX_SPACING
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
P = 200                                               # Number of pixels on a side of a square MPLC plane.
PIX_SPACING = 5 * um                                  # Pixel spacing (m).
NUM_PLANES = 1                                        # Number of planes in the MPLC.
EPOCHS = 90                                           # Number of EPOCHS.
K = 1e7                                                # Wavenumber of input light (m^-1).
OUTPUT_POS = 0.1                                       # Position in meters of output plane of model
NUM_MASKS = 100                                         # The number of phase masks used to train the model.
Z_CONST = 1e7                                          # The number that the zernike modes are multiplied by when producing aberrations to make them a noticable effect.

x, y = xy_coordinate_grids(P, PIX_SPACING)
kx, ky = kxky_coordinate_grids(P, PIX_SPACING)

# Learning rates for different parameters
lr_xy, lr_z, lr_ab = 0.0005, 0.0001, 0.0001

# Ranges for randomly generating phase masks
x_range = y_range = (-50*um, 50*um)
focal_len_range = (0.06, 0.14)

# Define real axial, lateral and aberation coeficient parameters
real_tilt_x = torch.tensor([0.0]).to(device)
real_tilt_y = torch.tensor([0.0]).to(device)
real_axial = torch.tensor([0.0]).to(device)
real_a_1 = torch.tensor([0.1]).to(device)
real_a_2 = torch.tensor([0.9]).to(device)

# Define guess at axial, lateral and aberation coeficient parameters.
guess_tilt_x = torch.tensor([-0.001]).to(device)
guess_tilt_y = torch.tensor([-0.003]).to(device)
guess_axial = torch.tensor([0.001]).to(device)
guess_a_1 = torch.tensor([0.5]).to(device)
guess_a_2 = torch.tensor([0.5]).to(device)

# Generate phase masks.
phase_masks = torch.empty(0, P, P)
for i in range(NUM_MASKS):
    lens_focal_len = (focal_len_range[0] - focal_len_range[1]) * torch.rand(1,1) + focal_len_range[1]
    lens_center_x_shift = (x_range[0] - x_range[1]) * torch.rand(1,1) + x_range[1]
    lens_center_y_shift = (y_range[0] - y_range[1]) * torch.rand(1,1) + y_range[1]
    phase_mask_func = PhaseMasks.FresnelLens(lens_focal_len, K, lens_center_x_shift, lens_center_y_shift).phase
    phase_mask = phase_mask_func(x, y).unsqueeze(dim=0)
    phase_masks = torch.cat((phase_masks, phase_mask), dim=0)
phase_masks = phase_masks.to(device)

# Generate input field
gauss_func = InputFields.Gaussian(50*um).gaussian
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
real_model = DigModels.MPLC(real_axial, real_tilt_x, real_tilt_y, real_a_1, real_a_2, z_1, z_2, phase_masks, OUTPUT_POS, Z_CONST, k_Zs, As, Bs).to(device)
guess_model = DigModels.MPLC(guess_axial, guess_tilt_x, guess_tilt_y, guess_a_1, guess_a_2, z_1, z_2, phase_masks, OUTPUT_POS, Z_CONST, k_Zs, As, Bs).to(device)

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
DisplayFunctions.display_ten_phase_masks(phase_masks)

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
for name, param in guess_model.named_parameters():
    if param.requires_grad:
        print(name, param.data)

DisplayFunctions.display_field(guess_model(in_field)[0], "Output of Trained Guess Model")
DisplayFunctions.display_loss_curve(loss_values)
plt.show()