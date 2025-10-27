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
import Training
import DisplayFunctions
import InputFields
import Functional
from PIL import Image
from scipy import io

#check to see if a GPU is availiable to use, if not a CPU is used
device = "cuda" if torch.cuda.is_available() else "cpu"
#device = "cpu"
print(f"Using device: {device}")

# Units
um = 1e-6

# HYPERPARAMETERS
P = 201                                               # Number of pixels on a side of a square MPLC plane. must be odd for fiber mode generation.
pix_spacing = 10.8 * um                               # Pixel spacing (m). if pix_spacing = 5um and P = 500, the total grid size is 2500um x 2500um.
num_planes = 4                                        # Number of planes in the MPLC.
EPOCHS = 1000                                         # Number of EPOCHS.
phase_mask_epochs = 2000                              # Number of epochs for learning phase masks.
early_stopping = EPOCHS                               # Number of previous loss values the current loss value must be greater than for the optimization to stop.
phase_learn_early_stopping = phase_mask_epochs
K = 9926043                                           # Wavenumber of input light (m^-1).
output_pos = 0.132                                    # Position in meters of output plane of model
num_masks = 50                                        # The number of phase masks on each plane used to train the model.
z_const = 1e7                                         # The number that the zernike modes are multiplied by when producing aberrations to make them a noticable effect.
gauss_std = 250 * um
gauss_offset = (0, 0)
noise_std = 0.003
lr_xy, lr_z, lr_ab = 0.0003, 0.0001, 0.005
lr_phases = 0.1
num_speckle_modes = 5
gauss_out_std = 50 * um
# Ranges for randomly selecting phase mask
x_range = y_range = (-375*um, 375*um)
focal_len_range = (0.15, 0.25)
# Error guesses of initial parameters
lateral_error = (-0.0001, 0.0001)
tilt_error = (Functional.shift_to_tilt_angle(lateral_error[0], K, P, pix_spacing), Functional.shift_to_tilt_angle(lateral_error[1], K, P, pix_spacing))
axial_error = (-0.001, 0.001)
ab_error = (-0.5, 0.5)
# Real parameters
real_tilt_x = 0.0 * torch.ones(num_planes + 1) # +1 for output plane
real_tilt_y = 0.0 * torch.ones(num_planes + 1) # +1 for output plane
real_a_1 = 0.5 * torch.ones(num_planes)
real_a_2 = 0.5 * torch.ones(num_planes)
real_axial = torch.linspace(output_pos / num_planes, output_pos, num_planes + 1) # +1 for output plane
design_transform = False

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

# Generate set of physical parameter training phase masks for each plane appart from the output plane.
phase_masks_list = Masks.gen_fresnel_mask_sets(num_planes, num_masks, focal_len_range, x_range, y_range, P, pix_spacing, K)
phase_masks_list = phase_masks_list.to(device)

x, y = Functional.xy_coordinate_grids(P, pix_spacing)
kx, ky = Functional.kxky_coordinate_grids(P, pix_spacing)

# Generate physical model input field.
gauss = InputFields.Gaussian(gauss_std, gauss_offset)
in_field = gauss.gaussian(x, y).to(device)

# Generate phase mask learner input field.
mat_data = io.loadmat('Modes.mat')
# Convert a specific variable to a PyTorch tensor.
tensor_data = torch.tensor(mat_data["F2"])
tensor_data = torch.transpose(tensor_data, 0, 2)
phase_learn_in_field = InputFields.gen_speckle_input_set(tensor_data, P, num_speckle_modes).to(device)

# Generate noise masks for the real model output.
noise_masks_list = []
noise_generator = Masks.RandomNoiseGenerator(noise_std, (num_masks, P, P))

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
phase_mask_model = DigModels.MPLCPhases(guess_axial, guess_tilt_x, guess_tilt_y, guess_a_1, guess_a_2, z_1,
                            z_2, rand_phase_masks_list, output_pos, z_const, k_Zs, As, Bs, num_planes).to(device)
phase_mask_optimizer = torch.optim.Adam(phase_mask_model.parameters(), lr=lr_phases)

# Define a target output for the phase mask learning model
# lightning = Image.open('lightning.png').convert("1")
# lightning = np.asarray(lightning)
# lightning = torch.tensor(lightning).to(device)
gauss_out_set = InputFields.gen_gaussian_output_set(num_speckle_modes, gauss_out_std, pix_spacing, x, y)
target = gauss_out_set.to(device)

if design_transform == True:
    # Train the phase masks to get a target output for the initial guess mask positions and abberations.
    DisplayFunctions.display_complex_field(phase_learn_in_field[0])
    DisplayFunctions.display_tensor(abs(target[0])**2, "Target Output")
    start = time.perf_counter()
    loss_values = Training.train_phase_masks(phase_mask_epochs, phase_learn_in_field, phase_mask_model, target, phase_mask_optimizer, phase_learn_early_stopping)     
    stop = time.perf_counter()
    print("Training took:", stop - start, "seconds\n")
    DisplayFunctions.display_tensor(abs(phase_mask_model(phase_learn_in_field[0]))**2, "Digital Model Output")
    DisplayFunctions.display_loss_curve(loss_values)

    # Transfer the phase masks to the real model and observe its output.
    parameters = [param.detach() for param in phase_mask_model.parameters()]
    real_model.phase_masks = parameters[0] # There is only one parameter for the phase mask model.
    DisplayFunctions.display_tensor(abs(real_model(phase_learn_in_field[0]))**2, "Output of the real model with learned masks")
    # Reset the phase masks to the ones used in physical parameter optimisation.
    real_model.phase_masks = phase_masks_list

# Display initial fields and phase masks
DisplayFunctions.display_ten_phase_masks(phase_masks_list[0])
DisplayFunctions.display_tensor(abs(in_field)**2, "Input Field Intensity")
DisplayFunctions.display_tensor(abs(guess_model(in_field)[0])**2, "Output of Initial Guess Model Intensity")
noise_set = noise_generator.gen_noise()
noise = noise_set[0].to(device)
DisplayFunctions.display_tensor(abs(abs(real_model(in_field)[0])**2 + noise), "Output of Real Model Intensity")

# Over a number of epochs, train the guess model to match the real model.
start = time.perf_counter()
loss_values, guess_param_arrays, real_param_arrays, names = Training.train_model(EPOCHS, in_field, real_model, guess_model, optimizer, noise_generator, early_stopping)     
stop = time.perf_counter()
print("Training took:", stop - start, "seconds\n")

# Display final results
DisplayFunctions.display_tensor(abs(guess_model(in_field)[0])**2, "Output of Trained Guess Model Intensity")
DisplayFunctions.display_parameter_evolutions(names, guess_param_arrays, real_param_arrays)
DisplayFunctions.display_parameter_comparison(guess_model, real_model)
DisplayFunctions.display_loss_curve(loss_values)
print("Loss without noise:",Training.intensity_loss(guess_model(in_field), real_model(in_field)))

if design_transform == True:
    # Transfer the models learned physical parameters to the phase mask learning model.
    DigModels.transfer_physical_params(phase_mask_model, guess_model)

    # Train the phase masks to get a target output for the initial guess mask positions and abberations.
    DisplayFunctions.display_complex_field(phase_learn_in_field[0])
    DisplayFunctions.display_tensor(abs(target[0])**2, "Target Output")
    start = time.perf_counter()
    loss_values = Training.train_phase_masks(phase_mask_epochs, phase_learn_in_field, phase_mask_model, target, phase_mask_optimizer, phase_learn_early_stopping)     
    stop = time.perf_counter()
    print("Training took:", stop - start, "seconds\n")
    DisplayFunctions.display_tensor(abs(phase_mask_model(phase_learn_in_field[0]))**2, "Digital Model Output (with correct physical parameters)")
    DisplayFunctions.display_loss_curve(loss_values)

    # Transfer the phase masks to the real model and observe its output.
    parameters = [param.detach() for param in phase_mask_model.parameters()]
    real_model.phase_masks = parameters[0] # There is only one parameter for the phase mask model.
    DisplayFunctions.display_tensor(abs(real_model(phase_learn_in_field[0]))**2, "Output of real model with learned masks and physical parameters.")

plt.show()
