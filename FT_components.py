import numpy as np


"Reading in a 2D complex fourier transform array and splits it its components (amplitude and phase) for individual storage. "

def complex_components(FT2D): 
    amplitude = np.abs(FT2D)
    phase = np.angle(FT2D)
    return amplitude, phase 

def FT_ccomponents(amplitude, phase):
    FT2D = amplitude * np.exp(1j * phase)
    return FT2D

np.random.seed(0)
FT2D = np.random.randn(128,128) + 1j*np.random.randn(128,128)

# Convert to amplitude and phase
amplitude, phase = complex_components(FT2D)

# Convert back
FT2D_reconstructed = FT_ccomponents(amplitude, phase)

# Check difference
error = np.max(np.abs(FT2D - FT2D_reconstructed))
print("Max reconstruction error:", error)