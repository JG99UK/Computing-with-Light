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
import InputFields


def func_to_tensor(func, P, PIX_SPACING):
    ys = torch.arange(- P//2, P//2, 1) * PIX_SPACING
    xs = torch.arange(- P//2, P//2, 1) * PIX_SPACING
    Y, X = torch.meshgrid(ys, xs, indexing="ij")
    return func(X,Y)

#check to see if a GPU is availiable to use, if not a CPU is used
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

torch.manual_seed(100)

# Global Constants
P = 500                                                # Number of pixels on a side of a square MPLC plane.
PIX_SPACING = 0.000005                                 # Pixel spacing (m).
NUM_PLANES = 1                                         # Number of planes in the MPLC.
EPOCHS = 500                                           # Number of EPOCHS.
K = 1e7                                                # Wavenumber of input light (m^-1).
OUTPUT_POS = 0.1                                       # Position in meters of output plane of model
NUM_MASKS = 30                                         # The number of phase masks used to train the model.
Z_CONST = 1e7                                          # The number that the zernike modes are multiplied by when producing aberrations to make them a noticable effect.

# Define real axial, lateral and aberation coeficient parameters
real_lateral_x = torch.tensor([0.0]).to(device)
real_lateral_y = torch.tensor([0.0]).to(device)
real_axial = torch.tensor([0.0]).to(device)
real_a_1 = torch.tensor([0.1]).to(device)
real_a_2 = torch.tensor([0.9]).to(device)

# Define guess at axial, lateral and aberation coeficient parameters
guess_lateral_x = torch.tensor([-0.01]).to(device)
guess_lateral_y = torch.tensor([-0.03]).to(device)
guess_axial = torch.tensor([0.01]).to(device)
guess_a_1 = torch.tensor([0.0]).to(device)
guess_a_2 = torch.tensor([0.0]).to(device)

phase_masks = PhaseMasks.gen_fresnel_masks(150, 150).to(device) # Tensor of phase masks
in_field = InputFields.gaussian(50).to(device)

# Generate two zernike modes
z_1_func = PhaseMasks.ZernikeMode(2, 2).phase
z_2_func = PhaseMasks.ZernikeMode(-2, 2).phase
z_1 = func_to_tensor(z_1_func, P, PIX_SPACING).to(device) * Z_CONST
z_2 = func_to_tensor(z_2_func, P, PIX_SPACING).to(device) * Z_CONST

# Initialize a "real" model and a model that tries to learn this "real" model.
real_model = DigModels.MPLC(real_axial, real_lateral_x, real_lateral_y, real_a_1, real_a_2, z_1, z_2, phase_masks).to(device)
guess_model = DigModels.MPLC(guess_axial, guess_lateral_x, guess_lateral_y, guess_a_1, guess_a_2, z_1, z_2, phase_masks).to(device)

optimizer = torch.optim.Adam(guess_model.parameters(), lr = 0.0001)

epoch_counts = []
loss_values = []
guess_model.train()  # Training mode

# over a number of epochs, train the guess model to match the real model.
start = time.perf_counter()
for epoch in range(EPOCHS):
    # Forwards pass
    guess_out = guess_model(in_field)
    real_out = real_model(in_field)
    loss = LossFunctions.loss_fn(real_out, guess_out)
    # Zero the grad attributes in each parameter.
    optimizer.zero_grad()
    # Backpropagate: calculates new grad attributes.
    loss.backward()
    # Step optimiser: performs a parameter update based on each paramaters grad attribute
    optimizer.step() 
if epoch % 10 == 0:
    epoch_counts.append(epoch)
    loss_values.append(loss.detach().cpu().numpy())
    print(f"Epoch: {epoch} | Train Loss: {loss}")
        
stop = time.perf_counter()
print("Training took:", stop - start, "seconds")
