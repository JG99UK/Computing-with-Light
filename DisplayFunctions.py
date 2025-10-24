"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Descroption: 
"""

import torch
from torch import nn
import matplotlib.pyplot as plt


def display_tensor(tensor: torch.Tensor, caption:str):
    """This function displays a tensor with a caption"""
    plt.figure(figsize=(8, 6))
    im = plt.imshow(tensor.detach().cpu().numpy())
    plt.colorbar(im)
    plt.title(caption)

def display_ten_phase_masks(phase_masks: torch.Tensor):
    phase_masks = phase_masks[:10]
    cols = 5
    rows = 2
    fig, axs = plt.subplots(rows, cols, figsize = (12, 8))
    for i in range(10):
        ax = axs[i // cols, i % cols]
        im = ax.imshow(phase_masks[i].cpu().numpy())
        ax.set_title(f"Phase Mask {i+1}")
        plt.colorbar(im, ax=ax)
    plt.tight_layout()

def display_loss_curve(loss_values: list):
    plt.figure(figsize=(8, 6))
    plt.plot(loss_values, marker='o')
    plt.title('Loss Curve')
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
    types = []
    for name in param_names:
        type_ = str(name).split(".")[0]
        if type_ not in types:
            types.append(type_)
    figures = [plt.figure(figsize=(8, 6)) for _ in types]
    for i in range(len(param_names)):
        guess_params = [parameters[i] for parameters in guess_param_arrays]
        real_params = [parameters[i] for parameters in real_param_arrays]
        name = str(param_names[i])
        type_ = name.split(".")[0]
        for i in range(len(figures)):
            if types[i] == type_:
                plt.figure(figures[i].number)
        plt.plot(guess_params, label='Guess Model '+ name)
        plt.plot(real_params, label='Real Model' + name)
        plt.title("Parameter: "+ type_)
        plt.xlabel('Epoch')
        plt.ylabel('Parameter')
        plt.legend()
        plt.grid(True)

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
    plt.imshow(RGB, origin='lower', extent=[0, field.shape[0], 0, field.shape[1]])
    plt.title("Complex Field (Amplitude = brightness, Phase = color)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.tight_layout()
    plt.show()