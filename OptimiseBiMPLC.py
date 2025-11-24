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
input_plane_tilt_x = torch.tensor([0]).to(device)
input_plane_tilt_y = torch.tensor([0]).to(device)
input_plane_axial = torch.tensor([0]).to(device)

# Generate guesses of the real parameters.
guess_tilt_x = PhysicalParams.gen_guess_params(real_tilt_x, tilt_error)
guess_tilt_y = PhysicalParams.gen_guess_params(real_tilt_y, tilt_error)
guess_axial = PhysicalParams.gen_guess_params(real_axial, axial_error)
guess_a_1 = PhysicalParams.gen_guess_params(real_a_1, ab_error)
guess_a_2 = PhysicalParams.gen_guess_params(real_a_2, ab_error)
guess_mirror_tilt_x = PhysicalParams.gen_guess_params(real_mirror_tilt_x, tilt_mirror_error)
guess_mirror_tilt_y = PhysicalParams.gen_guess_params(real_mirror_tilt_y, tilt_mirror_error)

# Generate sets of phase masks.
physical_phase_masks = Masks.gen_fresnel_mask_sets(num_planes, num_masks, focal_len_range, x_range, y_range, P, pix_spacing, K).to(device)
training_phase_masks = torch.zeros((num_planes, P, P)).to(device) # for initial physical parameter training.

# Generate planes for models using physical parameters and phase masks.
guess_planes = [DigModels.Plane(P, pix_spacing, input_plane_axial, input_plane_tilt_x, input_plane_tilt_y)] #Input plane
for i in range(num_planes):
    guess_planes.append(DigModels.PhysParamPhasePlane(P, pix_spacing, guess_axial[i], guess_tilt_x[i], guess_tilt_y[i], guess_a_1[i], guess_a_2[i], z_const, physical_phase_masks[i], device))
guess_planes.append(DigModels.ParamMirror(P, pix_spacing, guess_axial[-1], guess_tilt_x[-1], guess_tilt_y[-1], guess_mirror_tilt_x, guess_mirror_tilt_y, device))

real_planes = [DigModels.Plane(P, pix_spacing, input_plane_axial, input_plane_tilt_x, input_plane_tilt_y)]
for i in range(num_planes):
    real_planes.append(DigModels.PhysParamPhasePlane(P, pix_spacing, real_axial[i], real_tilt_x[i], real_tilt_y[i], real_a_1[i], real_a_2[i], z_const, physical_phase_masks[i], device))
real_planes.append(DigModels.ParamMirror(P, pix_spacing, real_axial[-1], real_tilt_x[-1], real_tilt_y[-1], real_mirror_tilt_x, real_mirror_tilt_y, device))

training_planes = [DigModels.Plane(P, pix_spacing, input_plane_axial, input_plane_tilt_x, input_plane_tilt_y)]
for i in range(num_planes):
    training_planes.append(DigModels.PhaseParamPhasePlane(P, pix_spacing, guess_axial[i], guess_tilt_x[i], guess_tilt_y[i], guess_a_1[i], guess_a_2[i], z_const, training_phase_masks[i], device))
training_planes.append(DigModels.Mirror(P, pix_spacing, guess_axial[-1], guess_tilt_x[-1], guess_tilt_y[-1], guess_mirror_tilt_x, guess_mirror_tilt_y, device))

# Generate input fields.
gauss = InputFields.gen_gauss(gauss_std, gauss_offset, P, pix_spacing).to(device) # for physical parameter training.
gaussian = InputFields.Field(gauss, P, pix_spacing, K, device)

# Input for phase training
speckle_mode_tensors = InputFields.gen_speckle_input_set(P, num_speckle_modes).to(device) # for phase mask training.
speckle_modes = InputFields.Field(speckle_mode_tensors, P, pix_spacing, K, device)

target_out = InputFields.gen_gaussian_output_set(num_speckle_modes, gauss_out_std, P, pix_spacing).to(device)
target_out = InputFields.Field(target_out, P, pix_spacing, K, device)

# Create object that generates noise masks for the real model output.
noise_generator = Masks.RandomNoiseGenerator(noise_std, (num_masks, P, P))

# Define models
real_model = DigModels.BiMPLC(real_planes).to(device)
guess_model = DigModels.BiMPLC(guess_planes).to(device)
phase_designer = DigModels.BiMPLC(training_planes).to(device)

unoptim_real_model = copy.deepcopy(real_model)
optim_phase_designer = copy.deepcopy(phase_designer)
optim_guess_model = copy.deepcopy(guess_model)
optim_real_model = copy.deepcopy(real_model)

# Define optimizers
phase_optimizer = torch.optim.Adam(phase_designer.parameters(), lr=lr_phases)
optim_phase_optimizer = torch.optim.Adam(optim_phase_designer.parameters(), lr=lr_phases)
learning_rates = []
for name, param in optim_guess_model.named_parameters():
    if name.endswith("x_tilt") or name.endswith("y_tilt"):
        lr = lr_xy
    elif name.endswith("axial_pos"):
        lr = lr_z
    elif name.endswith("a_1") or name.endswith("a_2"):
        lr = lr_ab
    elif name.endswith("mirror_tilt_x") or name.endswith("mirror_tilt_y"):
        lr = lr_mirror
    else:
        raise AttributeError("Unrecognised model attribute")
    learning_rates.append({'params': param, 'lr': lr})

optimizer = torch.optim.Adam(learning_rates)

#%% Training
# Train the phase masks and transfer to the real model.
phase_designer_loss = Training.train_phase_masks(phase_mask_epochs, speckle_modes, phase_designer, target_out, phase_optimizer, smoothness_weight, phase_learn_early_stopping) 
DigModels.transfer_phase_masks(phase_designer, unoptim_real_model)

physical_loss, guess_param_arrays, real_param_arrays, names = Training.train_model(EPOCHS, gaussian, real_model, optim_guess_model, optimizer, noise_generator, early_stopping) 

# Parameter Comparrisson
disp.display_parameter_comparison(optim_guess_model, real_model)

print("Loss without noise:",Training.intensity_loss(optim_guess_model(gaussian).field, real_model(gaussian).field, optim_guess_model, smoothness_weight))

# Transfer physical parameters to phase designer and retrain phase masks.
DigModels.transfer_physical_params(optim_guess_model, optim_phase_designer)
optim_phase_loss = Training.train_phase_masks(phase_mask_epochs, speckle_modes, optim_phase_designer, target_out, optim_phase_optimizer, smoothness_weight, phase_learn_early_stopping)  

# Transfer the learned phase masks to the real model.
DigModels.transfer_phase_masks(optim_phase_designer, optim_real_model)


#%% Visualisation
noise_set = noise_generator.gen_noise()
noise = noise_set[visualise_mode].to(device)

# Phase mask learning results
disp.display_tensor(abs(target_out.field[visualise_mode])**2, "Target Outputs")
speckle_mode =  InputFields.Field(speckle_mode_tensors[visualise_mode], P, pix_spacing, K, device)
disp.model(phase_designer, speckle_mode, "Digital Model Output (with initial physical parameters)")
disp.model(optim_phase_designer, speckle_mode, "Digital Model Output (with optimised physical parameters)")
disp.model(unoptim_real_model, speckle_mode, "Unoptimised Physical Parameter Phase Masks on the Real Model", noise=noise)
disp.model(optim_real_model, speckle_mode, "Optimised Physical Parameter Phase Masks on the Real Model", noise=noise)
# Physical parameter learning results
disp.model(guess_model, gaussian, "Initial Guess Model", noise=noise)
disp.model(optim_guess_model, gaussian, "Final Guess Model")
disp.model(real_model, gaussian,"Real Model", noise=noise)
# Parameter evolution
disp.display_parameter_evolutions(names, guess_param_arrays, real_param_arrays)
# Loss curves
disp.display_loss_curve(phase_designer_loss, "Phase Mask Learning Loss Curve (with initial physical parameters)")
disp.display_loss_curve(physical_loss, "Physical Parameter Learning Loss Curve")
disp.display_loss_curve(optim_phase_loss, "Phase Mask Learning Loss Curve (with optimised physical parameters)")
plt.show()