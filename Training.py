"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Descroption: 
"""

import torch


def intensity_loss(output: torch.Tensor, target : torch.Tensor) -> torch.tensor:
    """Sums the difference between the intensity of corresponding pixels in the two outputs"""
    return torch.sum(abs(abs(target)**2 - abs(output)**2))

def noise_intensity_loss(output: torch.Tensor, target : torch.Tensor, noise : torch.Tensor):
    return torch.sum(abs(abs(abs(target)**2 + noise) - abs(output)**2))

def train_model(epochs, in_field, real_model, guess_model, optimizer, noise_generator, n=10):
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
    noise_generator : Masks.RandomNoiseGenerator
        standard deviation of the normal distribution used to sample the noise.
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
    noise = noise_generator.gen_noise().to(in_field.device)
    epoch_counts = []
    loss_values = []
    guess_parameters = []
    real_parameters = []
    param_names = [name for name, param in guess_model.named_parameters()]
    guess_model.train()
    for epoch in range(epochs):
        guess_out = guess_model(in_field)
        real_out = real_model(in_field)
        loss = noise_intensity_loss(guess_out, real_out, noise)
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
    This function trains the model's phase masks to match a greyscale image over a number of epochs.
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
        loss = intensity_loss(guess_out, target)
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