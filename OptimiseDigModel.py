"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Descroption: 
"""
#%% Imports
import torch
import numpy as np
import matplotlib.pyplot as plt
import time
import DigModels
import PhaseMasks
import LossFunctions
import DisplayFunctions
import InputFields
import Functional

#%% Functions

def train_model(epochs, in_field, real_model, guess_model, optimizer, n=20):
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
    n : int, optional
        The number of epochs to check for early stopping. The default is 10.
    
    return : list, list, list, list
        loss_values : list
            A list of loss values recorded at each epoch.
        guess_parameters : list
            A list of the parameters of the guess model at each epoch.
        real_parameters : list
            A list of the parameters of the real model at each epoch.
    """
    epoch_counts = []
    loss_values = []
    guess_parameters = []
    real_parameters = []
    param_names = [name for name, param in guess_model.named_parameters()]
    guess_model.train()

    for epoch in range(epochs):
        guess_out = guess_model(in_field)
        real_out = real_model(in_field)
        loss = LossFunctions.loss_fn(real_out, guess_out)
        float_loss = float(loss.detach().cpu())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step() 
        epoch_counts.append(epoch)
        guess_parameters.append([param[1].detach().cpu().numpy() for param in guess_model.named_parameters()])
        real_parameters.append([param[1].detach().cpu().numpy() for param in real_model.named_parameters()])
        loss_values.append(float_loss)
        # Early stopping if loss has not decreased in the last n epochs
        if epoch > n and True not in [float_loss < loss_values[i] for i in range(epoch - n, epoch)]:
            print(f"Early stopping at epoch {epoch} with loss {loss}")
            break
        if epoch % 10 == 0:
            print(f"Epoch: {epoch} | Train Loss: {loss}")
    print(f"Final Train Loss: {loss}\n")
    return loss_values, guess_parameters, real_parameters, param_names

#%% Main Code

# Units
um = 1e-6

# HYPERPARAMETERS
P = 200                                               # Number of pixels on a side of a square MPLC plane.
PIX_SPACING = 10.8 * um                               # Pixel spacing (m). if PIX_SPACING = 5um and P = 500, the total grid size is 2500um x 2500um.
NUM_PLANES = 4                                        # Number of planes in the MPLC.
EPOCHS = 1000                                          # Number of EPOCHS.
K = 9926043                                           # Wavenumber of input light (m^-1).
OUTPUT_POS = 0.132                                    # Position in meters of output plane of model
NUM_MASKS = 20                                       # The number of phase masks on each plane used to train the model.
Z_CONST = 1e7                                         # The number that the zernike modes are multiplied by when producing aberrations to make them a noticable effect.
lr_xy, lr_z, lr_ab = 0.0001, 0.0001, 0.01 #on the order of the minimum loss.
x_range = y_range = (-375*um, 375*um)
focal_len_range = (0.15, 0.25)
tilt_error = (Functional.shift_to_tilt_angle(-0.0001, K, P, PIX_SPACING), Functional.shift_to_tilt_angle(0.0001, K, P, PIX_SPACING))
axial_error = (-0.001, 0.001)
ab_error = (-0.5, 0.5)
real_tilts = 0.0
real_abs = 0.5
gauss_std = 250 * um

#check to see if a GPU is availiable to use, if not a CPU is used
device = "cuda" if torch.cuda.is_available() else "cpu"
#device = "cpu"
print(f"Using device: {device}")

torch.manual_seed(100)

# Generate both sets of model parameters.
real_tilt_x, real_tilt_y, real_axial, real_a_1, real_a_2 = ([] for i in range(5))
guess_tilt_x, guess_tilt_y, guess_axial, guess_a_1, guess_a_2 = ([] for i in range(5))
for i in range(NUM_PLANES):
    real_axial_pos =  OUTPUT_POS / NUM_PLANES * i +  (OUTPUT_POS / NUM_PLANES) / 2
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
        phase_mask = PhaseMasks.gen_random_fresnel_mask(focal_len_range, x_range, y_range, P, PIX_SPACING, K)
        phase_masks = torch.cat((phase_masks, phase_mask), dim=0)
    phase_masks = phase_masks.to(device)
    phase_masks_list.append(phase_masks)

x, y = Functional.xy_coordinate_grids(P, PIX_SPACING)
kx, ky = Functional.kxky_coordinate_grids(P, PIX_SPACING)

# Generate input field
gauss = InputFields.Gaussian(gauss_std)
in_field = gauss.gaussian(x, y).to(device)

# Generate two zernike modes for representing aberrations.
z_1 = PhaseMasks.ZernikeMode(2, 2)
z_2 = PhaseMasks.ZernikeMode(-2, 2)
z_1 = z_1.phase(x, y).to(device) 
z_2 = z_2.phase(x, y).to(device) 

# Calculate other tensors needed for the model.
k_Zs = torch.sqrt(K ** 2 - kx ** 2 - ky ** 2).to(device)
As, Bs = (K * x).to(device), (K * y).to(device)

# Define models and optimizer.
real_model = DigModels.MPLC(real_axial, real_tilt_x, real_tilt_y, real_a_1, real_a_2, z_1, z_2,
                            phase_masks_list, OUTPUT_POS, Z_CONST, k_Zs, As, Bs, NUM_PLANES).to(device)
guess_model = DigModels.MPLC(guess_axial, guess_tilt_x, guess_tilt_y, guess_a_1, guess_a_2, z_1,
                            z_2, phase_masks_list, OUTPUT_POS, Z_CONST, k_Zs, As, Bs, NUM_PLANES).to(device)
optimizer = torch.optim.Adam([
    {'params': guess_model.x_tilt, 'lr': lr_xy},
    {'params': guess_model.y_tilt, 'lr': lr_xy},
    {'params': guess_model.axial_pos, 'lr': lr_z},
    {'params': guess_model.a_1, 'lr': lr_ab},
    {'params': guess_model.a_2, 'lr': lr_ab}
])

# Display initial fields and phase masks
DisplayFunctions.display_ten_phase_masks(phase_masks_list[0])
DisplayFunctions.display_field(in_field, "Input Field")
DisplayFunctions.display_field(real_model(in_field)[1], "Output of Real Model")
DisplayFunctions.display_field(guess_model(in_field)[1], "Output of Initial Guess Model")

# Over a number of epochs, train the guess model to match the real model.
start = time.perf_counter()
loss_values, guess_param_arrays, real_param_arrays, names = train_model(EPOCHS, in_field, real_model, guess_model, optimizer)     
stop = time.perf_counter()
print("Training took:", stop - start, "seconds\n")

# Display final results
DisplayFunctions.display_field(guess_model(in_field)[1], "Output of Trained Guess Model")
DisplayFunctions.display_parameter_evolutions(names, guess_param_arrays, real_param_arrays)
DisplayFunctions.display_parameter_comparison(guess_model, real_model)
DisplayFunctions.display_loss_curve(loss_values)
plt.show()
