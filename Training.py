"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Descroption: 
"""

import torch


def compute_phase_smoothness_penalty(phase_masks: torch.Tensor, weight: float = 1.0) -> torch.Tensor:
    """Compute penalty for rapid phase variations between adjacent pixels.
    
    Parameters
    - phase_masks: (H,W) or (N,H,W) tensor of phase values
    - weight: scalar weight for the penalty term
    
    Returns
    - penalty: scalar tensor representing total squared phase gradient
    
    The penalty uses central finite differences to approximate spatial derivatives.
    A lower penalty means smoother phase transitions.
    """  
    # Compute spatial gradients using central finite differences
    # Extract interior region to apply central differences
    # Central diff in x: gx[i,j] = (f[i,j+1] - f[i,j-1]) / 2
    # Central diff in y: gy[i,j] = (f[i+1,j] - f[i-1,j]) / 2
    # Use common interior: [1:-1, 1:-1] to ensure same shape
    
    gx = (phase_masks[:, 1:-1, 2:] - phase_masks[:, 1:-1, :-2]) / 2.0  # shape (N, H-2, W-2)
    gy = (phase_masks[:, 2:, 1:-1] - phase_masks[:, :-2, 1:-1]) / 2.0  # shape (N, H-2, W-2)
    
    # Account for the fact that phase is periodic (wrap differences to [-pi, pi])
    #gx = gx % 2 * torch.pi #torch.atan2(torch.sin(gx), torch.cos(gx))
    #gy = gy % 2 * torch.pi#torch.atan2(torch.sin(gy), torch.cos(gy))
    
    # Now both have same shape, compute squared magnitude of gradients
    grad_mag_sq = gx**2 + gy**2
    
    # Return mean squared gradient as penalty
    return weight * torch.mean(grad_mag_sq)


def intensity_loss(output: torch.Tensor, target : torch.Tensor, model = None, smoothness_weight: float = 0.0) -> torch.tensor:
    """Sums the difference between the intensity of corresponding pixels in the two outputs.
    
    Parameters
    - output: predicted output field
    - target: target output field
    - model: optional model object containing phase_masks to regularize
    - smoothness_weight: weight for phase smoothness penalty (0.0 = no penalty)
    
    Returns
    - total_loss: intensity loss + (optional) smoothness regularization penalty
    """
    intensity_term = torch.sum(abs(abs(target)**2 - abs(output)**2))
    
    if model is not None and hasattr(model, 'phase_masks') and smoothness_weight > 0.0:
        smoothness_penalty = compute_phase_smoothness_penalty(model.phase_masks, weight=smoothness_weight)
        return intensity_term + smoothness_penalty
    
    return intensity_term 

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

def train_phase_masks(epochs, in_field, model, target, optimizer, smoothness_weight, n=10):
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
        loss = intensity_loss(guess_out, target, model=model, smoothness_weight=smoothness_weight)
        float_loss = float(loss.detach().cpu())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # bound the phase masks between 0 and 2pi
        with torch.no_grad():
            model.phase_masks %= (2 * torch.pi)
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