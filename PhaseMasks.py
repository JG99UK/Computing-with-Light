"""
Created on Fri Sep 26 10:42:00 2025

@author: Jamie Graham

Descroption: 
"""
import torch
import matplotlib.pyplot as plt
import math

class ZernikeMode:
    def __init__(self, m, n):
        self.m = m
        self.n = n
    def phase(self, x, y):
        """This function calculates the phase profile of a Zernike mode with radial order n and azimuthal order m"""
        if self.m >= 0:
            radial = self.radial(x, y)
            phase = radial * torch.cos(abs(self.m) * torch.arctan2(y, x))
        else:
            radial = self.radial(x, y)
            phase = radial * torch.sin(abs(self.m) * torch.arctan2(y, x))
        return phase
    def radial(self, x, y):
        """This function calculates the radial component of a Zernike mode with radial order n and azimuthal order m"""
        tot = 0
        for k in range(0, (self.n - abs(self.m)) // 2 + 1):
            numerator = (-1)**k * math.factorial(self.n - k) * (x**2 + y**2)**(0.5 * self.n - k)
            denominator = math.factorial(k) * math.factorial(((self.n + abs(self.m)) // 2) - k) * math.factorial(((self.n - abs(self.m)) // 2) - k)
            tot += numerator / denominator
        return tot
    
class FresnelLens:
    def __init__(self, focal_len, k, shift_x, shift_y,):
        self.focal_len = focal_len
        self.k = k 
        self.shift_x = shift_x
        self.shift_y = shift_y 
    def phase(self, x, y):
        """This function calculates the phase profile of a Fresnel lens with focal length focal_len
        and wavenumber k, shifted laterally by shift_x and shift_y"""
        x = x + self.shift_x
        y = y + self.shift_y 
        return (self.k * (self.focal_len - (x**2 + y**2 + self.focal_len**2)**0.5)) % (2 * torch.pi)
