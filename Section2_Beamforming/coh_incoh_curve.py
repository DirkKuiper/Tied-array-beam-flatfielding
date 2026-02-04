#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt

if __name__ == "__main__":
    # Number of antennas
    nant = 20

    # Number of simulations
    nsim = 10000

    # Standard deviation in phase
    phase_std = np.linspace(0, 5, nsim)

    # Random phases scaled by standard deviation
    #phase_rnd = np.random.normal(0, 1, (nant, nsim)) * phase_std
    phase_rnd = np.random.uniform(-0.5, 0.5, (nant, nsim)) * phase_std

    # Coherent sum of weights
    coherent_sum = np.abs(np.sum(np.exp(-1j * np.pi * phase_rnd), axis=0))

    # Analytical curve (Eqn. 12) with a = (pi/2) * phase_std
    a = 0.5 * np.pi * phase_std
    sinc = np.sinc(a / np.pi)                     # sin(a)/a
    I_k = nant + nant * (nant - 1) * (sinc**2)
    analytical = I_k / (nant**2)

    # Gaussian case: rho = exp(-sigma^2)
    rho_gauss = np.exp(-phase_std**2)
    I_k_gauss = nant + nant * (nant - 1) * rho_gauss
    analytical_gauss = I_k_gauss / (nant**2)

    # Plot
    # A&A Style Settings
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
        "font.size": 14,
        "axes.labelsize": 16,
        "axes.titlesize": 16,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 12,
        "text.usetex": False # Use mathtext instead of latex for speed/compatibility
    })

    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Main curve (Analytical - Uniform) - Dashed blue line
    ax.plot(phase_std, analytical, "--", lw=2, color="tab:blue", label="Uniform phases")
    
    # Gaussian curve - Solid orange line
    ax.plot(phase_std, analytical_gauss, "-", lw=2, color="tab:orange", label="Gaussian phases")
    
    # Coherent limit (y=1)
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.text(4.9, 0.95, "coherent limit (1)", ha="right", va="center", fontsize=12)
    
    # Incoherent floor (y=1/N)
    floor = 1.0 / nant
    ax.axhline(floor, color="gray", ls=":", lw=1)
    ax.text(4.9, floor + 0.05, f"incoherent floor (1/$N$ = {floor:.3f})", ha="right", va="bottom", fontsize=12)
    
    # Labels
    ax.set_xlabel(r"$\sigma_{\delta}$ (phase RMS in radians)", fontsize=18)
    ax.set_ylabel("Normalized gain", fontsize=18)
    
    ax.legend()
    
    # Ticks
    ax.tick_params(direction='out', length=6, width=1)
    
    # Limits
    ax.set_ylim(0.01, 1.05)
    ax.set_xlim(-0.2, 5.2)
    
    plt.tight_layout()
    plt.savefig("coh_to_incoh.png", dpi=300)
    print("Saved coh_to_incoh.png")