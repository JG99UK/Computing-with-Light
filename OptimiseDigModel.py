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
import Masks
import LossFunctions
import DisplayFunctions
import InputFields
import Functional
from torch import nn
from PIL import Image


def train_model(epochs, in_field, real_model, guess_model, optimizer, noise, n=10):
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
    noise : torch.Tensor
        A tensor containing elements randomly selected from a normal distribution.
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
        loss = LossFunctions.noise_intensity_loss(real_out, guess_out, noise)
        float_loss = float(loss.detach().cpu())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_counts.append(epoch)
        guess_parameters.append([param.detach().cpu().numpy() for param in guess_model.parameters()])
        real_parameters.append([param.detach().cpu().numpy() for param in real_model.parameters()])
        loss_values.append(float_loss)
        # Early stopping if loss has not decreased in the last n epochs
        if epoch > n and True not in [float_loss < loss_values[i] for i in range(epoch - n, epoch)]:
            print(f"Early stopping at epoch {epoch} with loss {loss}")
            break
        if epoch % 10 == 0:
            print(f"Epoch: {epoch} | Train Loss: {loss}")
    print(f"Final Train Loss: {loss}\n")
    return loss_values, guess_parameters, real_parameters, param_names

def train_phase_masks(epochs, in_field, model, target, optimizer, n=10):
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
    model.train()
    for epoch in range(epochs):
        guess_out = model(in_field)
        loss = LossFunctions.intensity_loss(target, guess_out)
        float_loss = float(loss.detach().cpu())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_counts.append(epoch)
        loss_values.append(float_loss)
        # Early stopping if loss has not decreased in the last n epochs
        if epoch > n and True not in [float_loss < loss_values[i] for i in range(epoch - n, epoch)]:
            print(f"Early stopping at epoch {epoch} with loss {loss}")
            break
        if epoch % 10 == 0:
            print(f"Epoch: {epoch} | Train Loss: {loss}")
    print(f"Final Train Loss: {loss}\n")
    return loss_values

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

#check to see if a GPU is availiable to use, if not a CPU is used
device = "cuda" if torch.cuda.is_available() else "cpu"
#device = "cpu"
print(f"Using device: {device}")

# Units
um = 1e-6

# HYPERPARAMETERS
P = 200                                               # Number of pixels on a side of a square MPLC plane.
pix_spacing = 10.8 * um                               # Pixel spacing (m). if pix_spacing = 5um and P = 500, the total grid size is 2500um x 2500um.
num_planes = 4                                        # Number of planes in the MPLC.
EPOCHS = 500                                          # Number of EPOCHS.
phase_mask_epochs = 2000                              # Number of epochs for learning phase masks.
early_stopping = EPOCHS                               # Number of previous loss values the current loss value must be greater than for the optimization to stop.
K = 9926043                                           # Wavenumber of input light (m^-1).
output_pos = 0.132                                    # Position in meters of output plane of model
num_masks = 50                                        # The number of phase masks on each plane used to train the model.
z_const = 1e7                                         # The number that the zernike modes are multiplied by when producing aberrations to make them a noticable effect.
gauss_std = 250 * um
noise_std = 0.0000
lr_xy, lr_z, lr_ab = 0.0003, 0.0001, 0.005
# Ranges for randomly selecting phase mask
x_range = y_range = (-375*um, 375*um)
focal_len_range = (0.15, 0.25)
# Error guesses of initial parameters
lateral_error = (-0.0001, 0.0001)
tilt_error = (Functional.shift_to_tilt_angle(lateral_error[0], K, P, pix_spacing), Functional.shift_to_tilt_angle(lateral_error[1], K, P, pix_spacing))
axial_error = (-0.001, 0.001)
ab_error = (-0.5, 0.5)
# Real parameters
real_tilt_x = 0.0 * torch.ones(num_planes + 1)
real_tilt_y = 0.0 * torch.ones(num_planes + 1)
real_a_1 = 0.5 * torch.ones(num_planes)
real_a_2 = 0.5 * torch.ones(num_planes)
real_axial = torch.linspace(output_pos / num_planes, output_pos, num_planes + 1) # +1 for output plane

torch.manual_seed(100)

# Generate guesses of the real parameters.
guess_tilt_x, guess_tilt_y, guess_axial, guess_a_1, guess_a_2 = (torch.empty(0) for _ in range(5))
for i in range(num_planes + 1): # +1 for output plane
    guess_tilt_x = torch.cat((guess_tilt_x, torch.tensor([real_tilt_x[i] + (tilt_error[0] - tilt_error[1]) * torch.rand(1,1) + tilt_error[1]])), dim=0)
    guess_tilt_y = torch.cat((guess_tilt_y, torch.tensor([real_tilt_y[i] + (tilt_error[0] - tilt_error[1]) * torch.rand(1,1) + tilt_error[1]])), dim=0)
    guess_axial = torch.cat((guess_axial, torch.tensor([real_axial[i] + (axial_error[0] - axial_error[1]) * torch.rand(1,1) + axial_error[1]])), dim=0)
    if i != num_planes:  # No aberration on output plane
        guess_a_1 = torch.cat((guess_a_1, torch.tensor([real_a_1[i] + (ab_error[0] - ab_error[1]) * torch.rand(1,1) + ab_error[1]])), dim=0)
        guess_a_2 = torch.cat((guess_a_2, torch.tensor([real_a_2[i] + (ab_error[0] - ab_error[1]) * torch.rand(1,1) + ab_error[1]])), dim=0)

real_tilt_x, real_tilt_y, real_axial, real_a_1, real_a_2 = real_tilt_x.to(device), real_tilt_y.to(device), real_axial.to(device), real_a_1.to(device), real_a_2.to(device)
guess_tilt_x, guess_tilt_y, guess_axial, guess_a_1, guess_a_2 = guess_tilt_x.to(device), guess_tilt_y.to(device), guess_axial.to(device), guess_a_1.to(device), guess_a_2.to(device)

# Generate set of phase masks for each plane appart from the output plane.
phase_masks_list = Masks.gen_fresnel_mask_sets(num_planes, num_masks, focal_len_range, x_range, y_range, P, pix_spacing, K)
phase_masks_list = phase_masks_list.to(device)

x, y = Functional.xy_coordinate_grids(P, pix_spacing)
kx, ky = Functional.kxky_coordinate_grids(P, pix_spacing)

# Generate input field
gauss = InputFields.Gaussian(gauss_std)
in_field = gauss.gaussian(x, y).to(device)

# Generate noise masks for the real model output.
noise_masks_list = []
noise = Masks.RandomNoise(noise_std, (P, P))
noise = noise.gen_mask().to(device)

# Generate two zernike modes for representing aberrations.
z_1 = Masks.ZernikeMode(2, 2)
z_2 = Masks.ZernikeMode(-2, 2)
z_1 = z_1.phase(x, y).to(device) 
z_2 = z_2.phase(x, y).to(device) 

# Calculate other tensors needed for the model.
k_Zs = torch.sqrt(K ** 2 - kx ** 2 - ky ** 2).to(device)
As, Bs = (K * x).to(device), (K * y).to(device)

# Define models and optimizer for learning physical positions.
real_model = DigModels.MPLCPhysical(real_axial, real_tilt_x, real_tilt_y, real_a_1, real_a_2, z_1, z_2,
                            phase_masks_list, output_pos, z_const, k_Zs, As, Bs, num_planes).to(device)
guess_model = DigModels.MPLCPhysical(guess_axial, guess_tilt_x, guess_tilt_y, guess_a_1, guess_a_2, z_1,
                            z_2, phase_masks_list, output_pos, z_const, k_Zs, As, Bs, num_planes).to(device)
optimizer = torch.optim.Adam([
    {'params': guess_model.x_tilt, 'lr': lr_xy},
    {'params': guess_model.y_tilt, 'lr': lr_xy},
    {'params': guess_model.axial_pos, 'lr': lr_z},
    {'params': guess_model.a_1, 'lr': lr_ab},
    {'params': guess_model.a_2, 'lr': lr_ab}
])

# Generate a starting random phase mask for each plane used in the phase mask learner
rand_phase_masks_list = torch.empty(0, P, P)
for i in range(num_planes):
    phase_mask = torch.rand((P, P)).unsqueeze(0)
    rand_phase_masks_list = torch.cat((rand_phase_masks_list, phase_mask), dim=0)
rand_phase_masks_list = rand_phase_masks_list.to(device)

# Define models and optimizer for phase mask learner
phase_mask_model = DigModels.MPLC(guess_axial, guess_tilt_x, guess_tilt_y, guess_a_1, guess_a_2, z_1,
                            z_2, rand_phase_masks_list, output_pos, z_const, k_Zs, As, Bs, num_planes).to(device)
phase_mask_optimizer = torch.optim.Adam(phase_mask_model.parameters())

# Define a target output for the phase mask learning model
lightning = Image.open('lightning.png').convert("1")
lightning = np.asarray(lightning)
lightning = torch.tensor(lightning).to(device)
target = Functional.normalise(lightning)

# Train the phase masks to get a target output for the initial guess mask positions and abberations.
DisplayFunctions.display_tensor(target, "Target Output")
start = time.perf_counter()
loss_values = train_phase_masks(phase_mask_epochs, in_field, phase_mask_model, target, phase_mask_optimizer, early_stopping)     
stop = time.perf_counter()
print("Training took:", stop - start, "seconds\n")
DisplayFunctions.display_tensor(abs(phase_mask_model(in_field))**2, "Digital Model Output")
DisplayFunctions.display_loss_curve(loss_values)

# Transfer the phase masks to the real model and observe its output.
parameters = [param.detach() for param in phase_mask_model.parameters()]
real_model.phase_masks = parameters[0] # There is only one parameter for the phase mask model.
DisplayFunctions.display_tensor(abs(real_model(in_field))**2, "Output of the real model with learned masks")
# Reset the phase masks to the ones used in physical parameter optimisation.
real_model.phase_masks = phase_masks_list

# Display initial fields and phase masks
DisplayFunctions.display_ten_phase_masks(phase_masks_list[0])
DisplayFunctions.display_tensor(abs(in_field)**2, "Input Field Intensity")
DisplayFunctions.display_tensor(abs(guess_model(in_field)[0])**2, "Output of Initial Guess Model Intensity")
DisplayFunctions.display_tensor(abs(real_model(in_field)[0])**2 + noise, "Output of Real Model Intensity")

# Over a number of epochs, train the guess model to match the real model.
start = time.perf_counter()
loss_values, guess_param_arrays, real_param_arrays, names = train_model(EPOCHS, in_field, real_model, guess_model, optimizer, noise, early_stopping)     
stop = time.perf_counter()
print("Training took:", stop - start, "seconds\n")

# Display final results
DisplayFunctions.display_tensor(abs(guess_model(in_field)[0])**2, "Output of Trained Guess Model Intensity")
DisplayFunctions.display_parameter_evolutions(names, guess_param_arrays, real_param_arrays)
DisplayFunctions.display_parameter_comparison(guess_model, real_model)
DisplayFunctions.display_loss_curve(loss_values)

# Transfer the models learned physical parameters to the phase mask learning model.
transfer_physical_params(phase_mask_model, guess_model)

# Train the phase masks to get a target output for the initial guess mask positions and abberations.
DisplayFunctions.display_tensor(target, "Target Output")
start = time.perf_counter()
loss_values = train_phase_masks(phase_mask_epochs, in_field, phase_mask_model, target, phase_mask_optimizer, early_stopping)     
stop = time.perf_counter()
print("Training took:", stop - start, "seconds\n")
DisplayFunctions.display_tensor(abs(phase_mask_model(in_field))**2, "Digital Model Output (with correct physical parameters)")
DisplayFunctions.display_loss_curve(loss_values)

# Transfer the phase masks to the real model and observe its output.
parameters = [param.detach() for param in phase_mask_model.parameters()]
real_model.phase_masks = parameters[0] # There is only one parameter for the phase mask model.
DisplayFunctions.display_tensor(abs(real_model(in_field))**2, "Output of real model with learned masks and physical parameters.")
plt.show()
