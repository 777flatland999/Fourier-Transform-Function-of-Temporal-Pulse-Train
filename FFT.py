import numpy as np 
import matplotlib.pyplot as plt 



"Computes the 1D Fourier Transfrom of a 1D array."


import matplotlib.pyplot as plt

def FFT():
    # Hard coded sampling parameters 
    Hz = 700          # sampling frequency
    T = 1/Hz          # sampling interval
    quantity = 1000   # number of samples
    org = np.arange(quantity) * T  # time vector

    # Example signal representation: 50 Hz + 120 Hz 
    signal = 0.7*np.sin(2*np.pi*50*org) + 1.0*np.sin(2*np.pi*120*org)

    # Compute FFT
    fft_vals = np.fft.fft(signal)
    binHz = np.fft.fftfreq(quantity, T)

    # Real and imaginary parts in the cartesian realm 
    real_wave = fft_vals.real
    imag_wave = fft_vals.imag

    # Magnitude and phase in polar coordinates
    amplitude = np.abs(fft_vals) # cosine weighted 
    phase = np.angle(fft_vals)   # sine weighted 

    # Visualization
   # Plotting
    plt.figure(figsize=(14,12))

    # Time-domain signal
    plt.subplot(4,1,1)
    plt.plot(org, signal, color='blue')
    plt.title("Time Domain Signal")
    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude")

    # Real and Imaginary parts
    plt.subplot(4,1,2)
    plt.plot(binHz[:quantity //2], real_wave[:quantity//2], label="Real", color='green')
    plt.plot(binHz[:quantity//2], imag_wave[:quantity//2], label="Imag", color='red')
    plt.title("FFT: Real and Imaginary Parts")
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Value")
    plt.legend()

    # Amplitude spectrum
    plt.subplot(4,1,3)
    plt.stem(binHz[:quantity//2], amplitude[:quantity//2])
    plt.title("FFT: Amplitude Spectrum")
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("|X(f)|")

    # Phase spectrum
    plt.subplot(4,1,4)
    plt.stem(binHz[:quantity//2], phase[:quantity//2])
    plt.title("FFT: Phase Spectrum")
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Phase [rad]")

    plt.tight_layout()
    plt.show()

FFT()

