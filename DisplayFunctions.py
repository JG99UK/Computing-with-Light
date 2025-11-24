"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Description: 
"""

import torch
from torch import nn
import matplotlib.pyplot as plt
import DigModels
import copy

def model(model: DigModels.MPLC, input_field, caption, figsize=(3, 12), noise=None):
    """
    Plots:
      - phase masks for PhasePlane / PhysParamPhasePlane / PhaseParamPhasePlane
      - field intensities after each plane

    Creates one combined figure with 2 columns:
        Left:  Phase mask (when available)
        Right: Field intensity after plane

    Adds a colorbar at the end of each row.
    """
    num_planes = len(model.forward_seq)

    fig, axes = plt.subplots(2,num_planes,figsize=(figsize[0] * num_planes, figsize[1]),squeeze=False)
    fig.suptitle(caption)

    field = copy.deepcopy(input_field)

    ax_mask = axes[0, 0]
    ax_mask.axis("off")

    phase_im = None  # will keep the last phase image for colorbar

    for i, plane in enumerate(model.forward_seq):
        ax_mask = axes[0, i]

        # ---- PHASE MASK ----
        if isinstance(plane, (DigModels.PhasePlane,
                              DigModels.PhysParamPhasePlane,
                              DigModels.PhaseParamPhasePlane)):
            phase = (plane.phase_masks).detach().cpu().numpy()
            if phase.ndim == 3:
                phase = phase[0]

            phase_im = ax_mask.imshow(phase, cmap='twilight')
            ax_mask.set_title(f"Plane {i}: Phase Mask")

        elif isinstance(plane, (DigModels.ParamMirror, DigModels.Mirror)):
            mask = plane.gen_mirror_mask(field.wave_number)
            phase_im = ax_mask.imshow(mask.detach().cpu().numpy(), cmap='twilight')
            ax_mask.set_title(f"Plane {i}: Phase Mask")
        else:
            ax_mask.axis("off")

        # ---- PROPAGATE ----
        field = plane(field)

        # ---- INTENSITY ----
        ax_field = axes[1, i]
        intensity = torch.abs(field.field)**2
        if noise is not None:
            intensity += noise
        if intensity.ndim == 3:
            intensity = intensity[0]

        im_intensity = ax_field.imshow(intensity.detach().cpu().numpy(), cmap='inferno')
        ax_field.set_title(f"Intensity After Plane {i}")

        for ax in (ax_mask, ax_field):
            ax.set_xticks([])
            ax.set_yticks([])

    # ---------------------------------------------------------
    # Add colorbars (one for each row)
    # ---------------------------------------------------------

    # ---- Phase mask colorbar (top row) ----
    if phase_im is not None:
        fig.colorbar(phase_im,ax=axes[0, :],fraction=0.015,pad=0.02)

    # ---- Intensity colorbar (bottom row) ----
    fig.colorbar(im_intensity,ax=axes[1, :],fraction=0.015,pad=0.02)

def display_bi_model(model: nn.Module, in_field: torch.Tensor, caption, noise: torch.Tensor = None):
    model(in_field, display_steps=True)

def display_tensor(tensor: torch.Tensor, caption:str):
    """This function displays a tensor with a caption"""
    plt.figure(figsize=(8, 6))
    im = plt.imshow(tensor.detach().cpu().numpy())
    plt.colorbar(im)
    plt.title(caption)

def display_loss_curve(loss_values: list, caption: str):
    plt.figure(figsize=(8, 6))
    plt.title(caption)
    plt.plot(loss_values, marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.yscale('log')  # Logarithmic scale for better visibility of changes
    plt.grid(True)

def display_aberration(aberration: torch.Tensor):
    plt.figure(figsize=(8, 6))
    im = plt.imshow(aberration.cpu().numpy())
    plt.title('Aberration Phase Profile')
    plt.colorbar(im)

def display_parameter_comparison(guess_model: nn.Module, real_model:nn.Module):
    for guess_named_param, real_named_param in zip(guess_model.named_parameters(), real_model.named_parameters()):
        guess_name, guess_param = guess_named_param
        real_name, real_param = real_named_param
        if guess_param.requires_grad:
            print("Parameter:", guess_name," | Difference to real model", abs(float(guess_param.data) - float(real_param.data)))

def display_parameter_evolutions(param_names: list, guess_param_arrays: list, real_param_arrays: list):

    fig, axes = plt.subplots(5, 1, figsize=(10, 4 * 5), sharex=True)

    # ---- Plot parameters ----
    for idx, name in enumerate(param_names):
        # Extract evolution accross epochs.
        guess_params = [params[idx] for params in guess_param_arrays]
        real_params  = [params[idx] for params in real_param_arrays]
        if name.endswith("axial_pos"):
            plot_type(guess_params, real_params, name, "axial_pos", axes[0])
        elif name.endswith("x_tilt"):
            plot_type(guess_params, real_params, name, "tilt_x", axes[1])
        elif name.endswith("y_tilt"):
            plot_type(guess_params, real_params, name, "tilt_y", axes[2])
        elif name.endswith("a_1"):
            plot_type(guess_params, real_params, name, "a_1", axes[3])
        elif name.endswith("a_2"):
            plot_type(guess_params, real_params, name, "a_2", axes[4])

    axes[-1].set_xlabel("Epoch")

    plt.tight_layout()

def plot_type(guess_params, real_params, name, type_, ax):
    ax.plot(guess_params, label=f"Guess {name}")
    ax.plot(real_params, label=f"Real {name}")
    ax.set_title(f"Parameter Group: {type_}")
    ax.set_ylabel("Parameter value")
    ax.grid(True)
    ax.legend(fontsize=5)

def display_complex_field(field):
    device = field.device
    # Compute amplitude and phase
    amplitude = torch.abs(field)
    phase = torch.angle(field)

    # Normalize amplitude for display
    amplitude_norm = amplitude / amplitude.max()

    # Convert phase (−π to π) to hue (0 to 1)
    hue = (phase + torch.pi) / (2 * torch.pi)

    # Convert HSV to RGB for plotting
    # HSV: hue = phase, saturation = 1, value = normalized amplitude
    HSV = torch.stack((hue, torch.ones_like(hue).to(device), amplitude_norm), dim=-1).cpu().numpy()

    import matplotlib.colors as mcolors
    RGB = mcolors.hsv_to_rgb(HSV)

    # Plot
    plt.figure(figsize=(6,6))
    plt.imshow(RGB)
    plt.title("Complex Field (Amplitude = brightness, Phase = color)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.tight_layout()