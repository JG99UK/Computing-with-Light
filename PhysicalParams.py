import torch

def gen_guess_params(real_params: torch.Tensor, error_ranges: list):
    """Generates guess parameters based on real parameters and error ranges."""
    guess_params = torch.empty(0).to(real_params.device)
    for real_param in real_params:
        rand = torch.rand(1,1).to(real_params.device)
        error = (error_ranges[0] - error_ranges[1]) * rand + error_ranges[1]
        guess_param = real_param + error
        guess_params = torch.cat((guess_params, guess_param), dim=0)
    return guess_params.squeeze(dim=1)