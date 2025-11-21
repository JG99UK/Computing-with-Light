"""
Created on Fri Nov 7 16:07:00 2025

@author: Jamie Graham

Description: 
"""
#%% Imports
import torch
import matplotlib.pyplot as plt
import DigModels
import Masks
import Training
import DisplayFunctions as disp
import InputFields
import Functional
from scipy import io
import PhysicalParams
import copy

# Units
um = 1e-6

# Machine learning
EPOCHS = 200                                            # Number of EPOCHS.
phase_mask_epochs = 200                                 # Number of epochs for learning phase masks
early_stopping = EPOCHS                               # Number of previous loss values the current loss value must be greater than for the optimization to stop.
phase_learn_early_stopping = phase_mask_epochs
num_masks = 50                                        # The number of phase masks on each plane used to train the model.
smoothness_weight = 10                               # Weighting for phase smoothness penalty during phase mask training.

# Learning rates
lr_xy = 0.0003
lr_z = 0.0001
lr_ab = 0.005
lr_phases = 0.1
lr_mirror = 0.00001

# Ranges for randomly generating phase mask
x_range = (-375*um, 375*um)
y_range = (-375*um, 375*um)
focal_len_range = (0.15, 0.25)

# Input fields
num_speckle_modes = 5
gauss_std = 125 * um 
gauss_offset = (0, 0)

# Output fields
gauss_out_std = 50 * um

# Display parameters
visualise_mode = 0                                    # Which mode to visualise during training (0 to num_speckle_modes - 1)

# Physical parameters
K = 9926043                                           # Wavenumber of input light (m^-1).
output_pos = 0.05                                     # Position in meters of output plane of model
P = 201                                               # Number of pixels on a side of a square MPLC plane. must be odd for fiber mode generation.
pix_spacing = 10.8 * um                               # Pixel spacing (m). if pix_spacing = 5um and P = 500, the total grid size is 2500um x 2500um.
num_planes = 4                                        # Number of planes in the MPLC.
noise_std = 0.00
z_const = 1e7                                         # The number that the zernike modes are multiplied by when producing aberrations to make them a noticable effect.
real_tilt_x = 0.0
real_tilt_y = 0.0
real_a_1 = 0.5
real_a_2 = 0.5
real_mirror_tilt_x = 0.0
real_mirror_tilt_y = 0.0

# Error in physical parameters.
lateral_error = (-0.0001, 0.0001)
axial_error = (-0.001, 0.001)
ab_error = (-0.5, 0.5)
tilt_mirror_error = (-0.0001, 0.0001)

torch.manual_seed(100)

#check to see if a GPU is availiable to use, if not a CPU is used
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
torch.manual_seed(100)

tilt_error = (Functional.shift_to_tilt_angle(lateral_error[0], K, P, pix_spacing), Functional.shift_to_tilt_angle(lateral_error[1], K, P, pix_spacing))

# Generate real physical parameters.
real_tilt_x = real_tilt_x * torch.ones(num_planes + 1).to(device) # +1 for output plane
real_tilt_y = real_tilt_y * torch.ones(num_planes + 1).to(device) # +1 for output plane
real_a_1 = real_a_1 * torch.ones(num_planes).to(device)
real_a_2 = real_a_2 * torch.ones(num_planes).to(device)
real_mirror_tilt_x = torch.tensor([real_mirror_tilt_x]).to(device)
real_mirror_tilt_y = torch.tensor([real_mirror_tilt_y]).to(device)
real_axial = torch.linspace(output_pos / num_planes, output_pos, num_planes + 1).to(device) # +1 for output plane

# Generate guesses of the real parameters.
guess_tilt_x = PhysicalParams.gen_guess_params(real_tilt_x, tilt_error)
guess_tilt_y = PhysicalParams.gen_guess_params(real_tilt_y, tilt_error)
guess_axial = PhysicalParams.gen_guess_params(real_axial, axial_error)
guess_a_1 = PhysicalParams.gen_guess_params(real_a_1, ab_error)
guess_a_2 = PhysicalParams.gen_guess_params(real_a_2, ab_error)
guess_mirror_tilt_x = PhysicalParams.gen_guess_params(real_mirror_tilt_x, tilt_mirror_error)
guess_mirror_tilt_y = PhysicalParams.gen_guess_params(real_mirror_tilt_y, tilt_mirror_error)

# Generate coordinate grids.
x, y = Functional.xy_coordinate_grids(P, pix_spacing)
kx, ky = Functional.kxky_coordinate_grids(P, pix_spacing)

# Generate sets of phase masks.
physical_phase_masks = Masks.gen_fresnel_mask_sets(num_planes, num_masks, focal_len_range, x_range, y_range, P, pix_spacing, K).to(device)
training_phase_masks = torch.zeros((num_planes, P, P)).to(device) # for initial physical parameter training.

# Generate input fields.
gauss = InputFields.Gaussian(gauss_std, gauss_offset)
gaussian = gauss.gaussian(x, y).to(device) # for physical parameter training.
mat_data = io.loadmat('speckle_modes/Modes.mat')
tensor_data = torch.tensor(mat_data["F2"])
tensor_data = torch.transpose(tensor_data, 0, 2)
speckle_modes = InputFields.gen_speckle_input_set(tensor_data, P, num_speckle_modes).to(device) # for phase mask training.

# Generate target output fields for phase designer.
target_out = InputFields.gen_gaussian_output_set(num_speckle_modes, gauss_out_std, pix_spacing, x, y).to(device)

# Create object that generates noise masks for the real model output.
noise_generator = Masks.RandomNoiseGenerator(noise_std, (num_masks, P, P))

# Generate two zernike modes for representing aberrations. MAKE ONE LINE
z_1 = Masks.ZernikeMode(2, 2)
z_2 = Masks.ZernikeMode(-2, 2)
z_1 = z_1.phase(x, y).to(device) 
z_2 = z_2.phase(x, y).to(device) 

# Calculate other tensors needed for the model.
k_Zs = torch.sqrt(K ** 2 - kx ** 2 - ky ** 2).to(device)
As, Bs = (K * x).to(device), (K * y).to(device)

# Define models
real_model = DigModels.PhysicalBiMPLC(real_axial, real_tilt_x, real_tilt_y, real_a_1, real_a_2, real_mirror_tilt_x, real_mirror_tilt_y, z_1, z_2,
                            physical_phase_masks, z_const, k_Zs, As, Bs, num_planes).to(device)
guess_model = DigModels.PhysicalBiMPLC(guess_axial, guess_tilt_x, guess_tilt_y, guess_a_1, guess_a_2, guess_mirror_tilt_x, guess_mirror_tilt_y, z_1,
                            z_2, physical_phase_masks, z_const, k_Zs, As, Bs, num_planes).to(device)
phase_designer = DigModels.PhasesBiMPLC(guess_axial, guess_tilt_x, guess_tilt_y, guess_a_1, guess_a_2, guess_mirror_tilt_x, guess_mirror_tilt_y, z_1,
                            z_2, training_phase_masks, z_const, k_Zs, As, Bs, num_planes).to(device)

unoptim_real_model = copy.deepcopy(real_model)
optim_phase_designer = copy.deepcopy(phase_designer)
optim_guess_model = copy.deepcopy(guess_model)
optim_real_model = copy.deepcopy(real_model)

# Define optimizers
phase_optimizer = torch.optim.Adam(phase_designer.parameters(), lr=lr_phases)
optim_phase_optimizer = torch.optim.Adam(optim_phase_designer.parameters(), lr=lr_phases)
optimizer = torch.optim.Adam([
    {'params': optim_guess_model.x_tilt, 'lr': lr_xy},
    {'params': optim_guess_model.y_tilt, 'lr': lr_xy},
    {'params': optim_guess_model.axial_pos, 'lr': lr_z},
    {'params': optim_guess_model.a_1, 'lr': lr_ab},
    {'params': optim_guess_model.a_2, 'lr': lr_ab}
])

#%% Training
# Train the phase masks and transfer to the real model.
phase_designer_loss = Training.train_phase_masks(phase_mask_epochs, speckle_modes, phase_designer, target_out, phase_optimizer, smoothness_weight, phase_learn_early_stopping) 
DigModels.transfer_phase_masks(phase_designer, unoptim_real_model)

# Learn the physical parameters of the real model and compare to the real parameters.
physical_loss, guess_param_arrays, real_param_arrays, names = Training.train_model(EPOCHS, gaussian, real_model, optim_guess_model, optimizer, noise_generator, early_stopping)     
disp.display_parameter_comparison(optim_guess_model, real_model)
print("Loss without noise:",Training.intensity_loss(optim_guess_model(gaussian), real_model(gaussian)))

# Transfer physical parameters to phase designer and retrain phase masks.
DigModels.transfer_physical_params(optim_phase_designer, optim_guess_model)
optim_phase_loss = Training.train_phase_masks(phase_mask_epochs, speckle_modes, optim_phase_designer, target_out, optim_phase_optimizer, smoothness_weight, phase_learn_early_stopping)  

# Transfer the learned phase masks to the real model.
DigModels.transfer_phase_masks(optim_phase_designer, optim_real_model)

#%% Visualisation
noise_set = noise_generator.gen_noise()
noise = noise_set[visualise_mode].to(device)
# Phase mask learning results
disp.display_tensor(abs(target_out[visualise_mode])**2, "Target Output")
disp.display_bi_model(phase_designer, speckle_modes[visualise_mode], "Digital Model Output (with initial physical parameters)")
disp.display_bi_model(optim_phase_designer, speckle_modes[visualise_mode], "Digital Model Output (with optimised physical parameters)")
disp.display_bi_model(unoptim_real_model, speckle_modes[visualise_mode], "Unoptimised Physical Parameter Phase Masks on the Real Model", noise=noise)
disp.display_bi_model(optim_real_model, speckle_modes[visualise_mode], "Optimised Physical Parameter Phase Masks on the Real Model", noise=noise)
# Physical parameter learning results
disp.display_bi_model(guess_model, gaussian, "Initial Guess Model", noise=noise)
disp.display_bi_model(optim_guess_model, gaussian, "Final Guess Model")
disp.display_bi_model(real_model, gaussian,"Real Model", noise=noise)
# Parameter evolution
disp.display_parameter_evolutions(names, guess_param_arrays, real_param_arrays)
# Loss curves
disp.display_loss_curve(phase_designer_loss, "Phase Mask Learning Loss Curve (with initial physical parameters)")
disp.display_loss_curve(physical_loss, "Physical Parameter Learning Loss Curve")
disp.display_loss_curve(optim_phase_loss, "Phase Mask Learning Loss Curve (with optimised physical parameters)")
plt.show()

# # Define models
# real_model = DigModels.PhysicalBiMPLC(real_axial, real_tilt_x, real_tilt_y, real_a_1, real_a_2, real_mirror_tilt_x, real_mirror_tilt_y, z_1, z_2,
#                             physical_phase_masks, z_const, k_Zs, As, Bs, num_planes).to(device)
# guess_model = DigModels.PhysicalBiMPLC(guess_axial, guess_tilt_x, guess_tilt_y, guess_a_1, guess_a_2, guess_mirror_tilt_x, guess_mirror_tilt_y, z_1,
#                             z_2, physical_phase_masks, z_const, k_Zs, As, Bs, num_planes).to(device)
# phase_designer = DigModels.PhasesBiMPLC(guess_axial, guess_tilt_x, guess_tilt_y, guess_a_1, guess_a_2, guess_mirror_tilt_x, guess_mirror_tilt_y, z_1,
#                             z_2, training_phase_masks, z_const, k_Zs, As, Bs, num_planes).to(device)

# # Define optimizers.
# phase_optimizer = torch.optim.Adam(phase_designer.parameters(), lr=lr_phases)
# optimizer = torch.optim.Adam([
#     {'params': guess_model.x_tilt, 'lr': lr_xy},
#     {'params': guess_model.y_tilt, 'lr': lr_xy},
#     {'params': guess_model.axial_pos, 'lr': lr_z},
#     {'params': guess_model.a_1, 'lr': lr_ab},
#     {'params': guess_model.a_2, 'lr': lr_ab},
#     {'params': guess_model.mirror_tilt_x, 'lr': lr_mirror},
#     {'params': guess_model.mirror_tilt_y, 'lr': lr_mirror}
# ])

# # Train the phase masks and transfer to the real model.
# phase_designer_loss = Training.train_phase_masks(phase_mask_epochs, speckle_modes, phase_designer, target_out, phase_optimizer, phase_learn_early_stopping) 
# DigModels.transfer_bi_phase_masks(phase_designer, real_model)
# phase_designer_out = phase_designer(speckle_modes[visualise_mode])
# phases_real_out = real_model(speckle_modes[visualise_mode])

# # Reset the phase masks on the real model.
# real_model.phase_masks = physical_phase_masks

# # Store the output of the initial guess model and real for display later.
# guess_out = guess_model(gaussian)[visualise_mode]
# real_out = real_model(gaussian)[visualise_mode]

# # Learn the physical parameters of the real model and compare to the real parameters.
# physical_loss, guess_param_arrays, real_param_arrays, names = Training.train_model(EPOCHS, gaussian, real_model, guess_model, optimizer, noise_generator, early_stopping)     
# optim_guess_out = guess_model(gaussian)[visualise_mode]
# DisplayFunctions.display_parameter_comparison(guess_model, real_model)
# print("Loss without noise:",Training.intensity_loss(guess_model(gaussian), real_model(gaussian)))

# # Transfer physical parameters to phase designer and retrain phase masks.
# DigModels.transfer_bi_physical_params(phase_designer, guess_model)
# optim_phase_loss = Training.train_phase_masks(phase_mask_epochs, speckle_modes, phase_designer, target_out, phase_optimizer, phase_learn_early_stopping)     
# optim_phase_designer_out = phase_designer(speckle_modes[visualise_mode])

# # Transfer the learned phase masks to the real model and observe its output.
# DigModels.transfer_bi_phase_masks(phase_designer, real_model)
# optim_real_out = real_model(speckle_modes[visualise_mode])

# #%% Visualisation
# noise_set = noise_generator.gen_noise()
# noise = noise_set[visualise_mode].to(device)

# # Display results of phase mask learning for unknown physical parameters.
# DisplayFunctions.display_complex_field(speckle_modes[visualise_mode])
# DisplayFunctions.display_tensor(abs(target_out[visualise_mode])**2, "Target Output")
# DisplayFunctions.display_tensor(abs(phase_designer_out)**2, "Digital Model Output")
# DisplayFunctions.display_loss_curve(phase_designer_loss)
# DisplayFunctions.display_tensor(abs(phases_real_out)**2, "Output of the real model with learned masks")

# # Display results of physical parameter learning
# DisplayFunctions.display_ten_phase_masks(physical_phase_masks[0])
# DisplayFunctions.display_tensor(abs(gaussian)**2, "Input Field Intensity")
# DisplayFunctions.display_tensor(abs(guess_out)**2, "Output of Initial Guess Model Intensity")
# DisplayFunctions.display_tensor(abs(abs(real_out)**2 + noise), "Noisy Output of Real Model Intensity")
# DisplayFunctions.display_tensor(abs(optim_guess_out)**2, "Output of Trained Guess Model Intensity")
# DisplayFunctions.display_parameter_evolutions(names, guess_param_arrays, real_param_arrays)
# DisplayFunctions.display_loss_curve(physical_loss)

# # Display results of phase mask learning for optimised physical parameters.
# DisplayFunctions.display_tensor(abs(optim_phase_designer_out)**2, "Digital Model Output (with correct physical parameters)")
# DisplayFunctions.display_loss_curve(optim_phase_loss)
# DisplayFunctions.display_tensor(abs(optim_real_out)**2, "Output of real model with learned masks and physical parameters.")
# out = phase_designer(speckle_modes, display_steps=True)
# out = real_model(speckle_modes, display_steps=True)
# DisplayFunctions.display_tensor(phase_designer.phase_masks[0], "Learned Phase Mask 1")
# DisplayFunctions.display_tensor(phase_designer.phase_masks[1], "Learned Phase Mask 2")
# DisplayFunctions.display_tensor(phase_designer.phase_masks[2], "Learned Phase Mask 3")
# DisplayFunctions.display_tensor(phase_designer.phase_masks[3], "Learned Phase Mask 4")
# plt.show()
