# Units
um = 1e-6

# Machine learning
EPOCHS = 200                                           # Number of EPOCHS.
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
lr_mirror = 0.0001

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
model_type = "bi"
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