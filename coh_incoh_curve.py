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

    # Analytical curve (Eqn. 14) with a = (pi/2) * phase_std
    a = 0.5 * np.pi * phase_std
    sinc = np.sinc(a / np.pi)                     # sin(a)/a
    I_k = nant + nant * (nant - 1) * (sinc**2)
    analytical = np.sqrt(I_k) / nant

    # Plot
    fig, ax = plt.subplots()
    ax.plot(phase_std, coherent_sum / nant, label="Coherent sum")
    ax.plot(phase_std, analytical, "k--", label="Analytical solution (Eqn. 14)")
    ax.axhline(np.sqrt(nant) / nant, color="C1", label="Incoherent sum")
    ax.legend()
    ax.set_xlabel("Standard deviation in phase (rad)")
    ax.set_ylabel("Coherency")
    plt.show()