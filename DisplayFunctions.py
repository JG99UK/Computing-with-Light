"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Descroption: 
"""

import torch
from torch import nn
import matplotlib.pyplot as plt


def display_field(field: torch.Tensor, caption:str):
    """This function displays the amplitude of an input field with a caption"""
    plt.figure(figsize=(8, 6))
    plt.imshow(abs(field).detach().cpu().numpy())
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
    for guess_named_param, real_named_param in zip(guess_model.named_parameters(), real_model.named_parameters()):
        guess_name, guess_param = guess_named_param
        real_name, real_param = real_named_param
        if guess_param.requires_grad:
            print("Parameter:", guess_name, "| Difference to real model", abs(float(guess_param.data) - float(real_param.data)))

def display_parameter_evolutions(param_names: list, guess_param_arrays: list, real_param_arrays: list):
    types = []
    for name in param_names:
        type_ = str(name).split(".")[0]
        if type_ not in types:
            types.append(type_)
    figures = [plt.figure(figsize=(8, 6)) for _ in types]
    print(len(types))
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