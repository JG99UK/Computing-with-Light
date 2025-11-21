"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Description: 
"""

import torch
from torch import nn
import matplotlib.pyplot as plt

def display_model(model: nn.Module, in_field: torch.Tensor, caption, noise: torch.Tensor = None):
    """
    Display phase masks (top row) and corresponding field intensities (bottom row),
    with single shared colorbars per row.
    """

    device = in_field.device
    field = in_field.clone().to(device)

    num_masks = len(model.phase_masks)
    num_fields = num_masks + 2  # input + after each mask + output

    # Precompute global min/max for phase masks
    pm_list = []
    for phase_mask in model.phase_masks:
        pm = phase_mask[0] if phase_mask.dim() == 3 else phase_mask
        pm_list.append(pm.detach().cpu().numpy())

    if len(pm_list) > 0:
        pm_min = min(pm.min() for pm in pm_list)
        pm_max = max(pm.max() for pm in pm_list)
    else:
        pm_min, pm_max = 0, 1

    # Precompute global min/max for intensities
    fields = []
    fields.append(("Input Field", field))

    # propagate through masks
    tmp_field = field.clone()
    for i in range(num_masks):
        tmp_field = model.prop_step(tmp_field, i-1, i)
        fields.append((f"After Mask {i+1}", tmp_field))
        
    # output 
    tmp_field = model.prop_step(tmp_field, num_masks - 1, num_masks)
    output_field = tmp_field + noise.to(device) if noise is not None else tmp_field
    fields.append(("Output Field", output_field))

    intensity_list = []
    for _, fld in fields:
        if fld.dim() == 3:
            fld = fld[0]
        intensity = abs(fld.detach().cpu().numpy()) ** 2
        intensity_list.append(intensity)

    inten_min = min(I.min() for I in intensity_list)
    inten_max = max(I.max() for I in intensity_list)

    # Create figure
    fig, axes = plt.subplots(
        2, num_fields,
        figsize=(3 * num_fields, 7),
        constrained_layout=True
    )
    fig.suptitle(caption, fontsize=16)
    # ------------------ TOP ROW: PHASE MASKS -------------------
    total_slots = num_fields
    start_col = (total_slots - num_masks) // 2

    # Empty axes first
    for ax in axes[0]:
        ax.axis('off')

    # Draw masks
    for i, pm in enumerate(pm_list):
        ax = axes[0, start_col + i]
        im_top = ax.imshow(pm, cmap='twilight', vmin=pm_min, vmax=pm_max)
        ax.set_title(f"Phase Mask {i+1}", fontsize=12)
        ax.axis('off')

    # Shared colorbar for phase masks
    fig.colorbar(im_top, ax=axes[0].tolist(), fraction=0.046, pad=0.04)

    # ------------------ BOTTOM ROW: INTENSITIES -------------------
    for idx, (title, fld) in enumerate(fields):
        if fld.dim() == 3:
            fld = fld[0]
        intensity = abs(fld.detach().cpu().numpy()) ** 2

        ax = axes[1, idx]
        im_bottom = ax.imshow(intensity, cmap='inferno', vmin=inten_min, vmax=inten_max)
        ax.set_title(title, fontsize=12)
        ax.axis('off')

    # Shared colorbar for intensities
    fig.colorbar(im_bottom, ax=axes[1].tolist(), fraction=0.046, pad=0.04)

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
    for guess_named_params, real_named_params in zip(guess_model.named_parameters(), real_model.named_parameters()):
        guess_names, guess_params = guess_named_params
        real_names, real_params = real_named_params
        if guess_params.requires_grad:
            for i in range(len(guess_params)):
                print("Parameter:", guess_names, i," | Difference to real model", abs(float(guess_params[i].data) - float(real_params[i].data)))

def display_parameter_evolutions(param_names: list, guess_param_arrays: list, real_param_arrays: list):
    """
    Plot the evolution of parameters for guess and real models on one figure.
    Parameters of the form 'type.name' are grouped into subplots by 'type'.
    """

    # ---- Determine unique types ----
    types = []
    param_to_type = {}
    for name in param_names:
        type_ = name.split(".")[0]
        param_to_type[name] = type_
        if type_ not in types:
            types.append(type_)

    # ---- Create subplots, one per type ----
    fig, axes = plt.subplots(len(types), 1, figsize=(10, 4 * len(types)), sharex=True)
    
    # Ensure axes is iterable even if there's only one
    if len(types) == 1:
        axes = [axes]

    # Map type to axis
    type_to_ax = {t: ax for t, ax in zip(types, axes)}

    # ---- Plot parameters ----
    for idx, name in enumerate(param_names):
        type_ = param_to_type[name]
        ax = type_to_ax[type_]

        # Extract evolution across epochs
        guess_params = [params[idx] for params in guess_param_arrays]
        real_params  = [params[idx] for params in real_param_arrays]

        ax.plot(guess_params, label=f"Guess {name}")
        ax.plot(real_params, label=f"Real {name}")

    # ---- Format each subplot ----
    for t, ax in type_to_ax.items():
        ax.set_title(f"Parameter Group: {t}")
        ax.set_ylabel("Parameter value")
        ax.grid(True)
        ax.legend(fontsize=5)

    axes[-1].set_xlabel("Epoch")

    plt.tight_layout()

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