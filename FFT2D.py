import numpy as np
import matplotlib.pyplot as plt

# A function that reads a 2D iarray alonside hardcoded parameters. 
# This Function returns spatial samples along the fx axis and fy axis. 
# The result is an image of the complex spatial domain.  

def FFT2D(array2D, dx, dy):
    Ny, Nx = array2D.shape
    FT2D = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(array2D)))
    fx = np.fft.fftshift(np.fft.fftfreq(Nx, d=dx))
    fy = np.fft.fftshift(np.fft.fftfreq(Ny, d=dy))
    return fx, fy, FT2D

# Hard coded variables
Nx, Ny = 256, 256
dx, dy = 0.01, 0.01   # spatial sampling steps

# Gaussian Smoothing
x = np.arange(-Nx//2, Nx//2) * dx
y = np.arange(-Ny//2, Ny//2) * dy
X, Y = np.meshgrid(x, y)
sigma_space = 0.05
array2D = np.exp(-(X**2 + Y**2)/(2*sigma_space**2))

# Compute 2D FT
fx, fy, FT2D = FFT2D(array2D, dx, dy)

# Gaussian in frequency domain with hard coded FWHM (cycles/unit) 

FWHM_f = 0.1
sigma_f = FWHM_f / (2*np.sqrt(2*np.log(2)))

FX, FY = np.meshgrid(fx, fy)
gaussian_freq = np.exp(-(FX**2 + FY**2)/(2*sigma_f**2))

# Plots of the 2D Fourier Transform in complex form
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.imshow(np.abs(FT2D), extent=[fx[0], fx[-1], fy[0], fy[-1]], cmap='inferno')
plt.title("2D Fourier Transform (Magnitude)")
plt.xlabel("fx [cycles/unit]")
plt.ylabel("fy [cycles/unit]")

plt.subplot(1,2,2)
plt.imshow(gaussian_freq, extent=[fx[0], fx[-1], fy[0], fy[-1]], cmap='viridis')
plt.title("2D Gaussian in Frequency Domain")
plt.xlabel("fx [cycles/unit]")
plt.ylabel("fy [cycles/unit]")

plt.tight_layout()
plt.show()
