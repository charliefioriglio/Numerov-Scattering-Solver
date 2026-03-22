"""
Problem B: 3He-3He scattering with Lennard-Jones potential.

V(r) = 4*epsilon * [(sigma/r)^12 - (sigma/r)^6]
sigma = 2.556 A, epsilon = 10.22 K
Reduced mass = m_He3 / 2 (equal-mass scattering)
Phase shifts for l = 0, 1, 2 up to k = 2 A^-1
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scattering import compute_phase_shifts, setup_plot_style

# ---- Physical constants ----
hbar = 1.054571817e-34   # J s
kB = 1.380649e-23        # J/K
m_He3_kg = 3.016029 * 1.66053906660e-27  # kg
mu = m_He3_kg / 2.0      # reduced mass

# hbar^2/(2*mu) in K * Angstrom^2
hbar2_over_2mu = (hbar**2 / (2.0 * mu)) / kB * 1e20  # K A^2
print(f"hbar^2/(2*mu) = {hbar2_over_2mu:.4f} K A^2")

# ---- Potential parameters ----
sigma_lj = 2.556   # Angstrom
epsilon_lj = 10.22  # K


def V_lj(r):
    sr6 = (sigma_lj / r)**6
    return 4.0 * epsilon_lj * (sr6**2 - sr6)


# ---- Grid ----
# Start at r = 1.0 A where V ~ 3.2e6 K (wavefunction negligible)
r_start = 1.0    # A
r_max = 15.0     # A
h = 0.002        # A
r_array = np.arange(r_start, r_max + h / 2, h)

# ---- Energy grid: k from 0.01 to 2.0 A^-1 ----
N_k = 200
k_values = np.linspace(0.01, 2.0, N_k)
energies = k_values**2 * hbar2_over_2mu  # E = hbar^2 k^2 / (2*mu) in K
print(f"Energy range: {energies[0]:.4f} to {energies[-1]:.2f} K")

# ---- Compute phase shifts for l = 0, 1, 2 ----
print("Computing phase shifts ...")
all_deltas = {}
for ell in range(3):
    print(f"  l = {ell}")
    deltas = compute_phase_shifts(energies, V_lj, hbar2_over_2mu, ell, r_array)
    all_deltas[ell] = deltas

# Plot: Phase shifts vs energy
setup_plot_style()

fig, ax = plt.subplots()
for ell in range(3):
    ax.plot(energies, np.degrees(all_deltas[ell]), label=rf'$\ell = {ell}$')

ax.set_xlabel('Energy (K)')
ax.set_ylabel(r'$\delta_\ell$ (degrees)')
ax.set_title(r'Phase shifts: $^3$He-$^3$He (Lennard-Jones)')
ax.legend()
ax.axhline(0, color='k', linewidth=0.5)
fig.tight_layout()
fig.savefig('phase_shifts_b.png', dpi=150)
print("Saved phase_shifts_b.png")

print("\nDone.")
