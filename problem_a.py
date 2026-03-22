"""
Problem A: Nucleon-16O scattering with Woods-Saxon potential.

V(r) = V0 / (1 + exp((r - R0) / a))
V0 = -51 MeV, R0 = r0 * A^(1/3), r0 = 1.27 fm, a = 0.67 fm, A = 16
mc^2 = 939 MeV
Energy range: 0 to 25 MeV
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scattering import (
    compute_phase_shifts, differential_cross_section,
    total_cross_section, setup_plot_style
)

# ---- Physical constants and potential parameters ----
hbar_c = 197.3270  # MeV fm
mc2 = 939.0        # MeV
hbar2_over_2m = hbar_c**2 / (2.0 * mc2)   # 20.734 MeV fm^2

V0 = -51.0   # MeV
r0 = 1.27     # fm
a_ws = 0.67   # fm
A = 16
R0 = r0 * A**(1.0 / 3.0)  # 3.200 fm


def V_woods_saxon(r):
    return V0 / (1.0 + np.exp((r - R0) / a_ws))


# ---- Grid ----
h = 0.02       # fm
r_max = 15.0   # fm
r_array = np.arange(0.0, r_max + h / 2, h)

# ---- Energy grid ----
N_E = 200
energies = np.linspace(0.1, 25.0, N_E)

# At highest energy, kR0 ~ sqrt(25/20.73) * 3.2 ~ 3.5, so l_max ~10 is safe.
ell_max_global = 10

# ---- Compute phase shifts for each partial wave ----
print("Computing phase shifts ...")
all_deltas = {}
for ell in range(ell_max_global + 1):
    print(f"  l = {ell}")
    deltas = compute_phase_shifts(energies, V_woods_saxon,
                                  hbar2_over_2m, ell, r_array,
                                  r_pot_range=R0 + 5 * a_ws)
    all_deltas[ell] = deltas

# ---- Setup plots ----
setup_plot_style()

# Plot 1: Phase shifts vs energy
fig1, ax1 = plt.subplots()
for ell in range(ell_max_global + 1):
    d_deg = np.degrees(all_deltas[ell])
    if np.max(np.abs(d_deg)) > 0.5:  # only plot non-negligible
        ax1.plot(energies, d_deg, label=rf'$\ell = {ell}$')

ax1.set_xlabel('Energy (MeV)')
ax1.set_ylabel(r'$\delta_\ell$ (degrees)')
ax1.set_title(r'Phase shifts: nucleon-$^{16}$O (Woods-Saxon)')
ax1.legend()
ax1.axhline(0, color='k', linewidth=0.5)
fig1.tight_layout()
fig1.savefig('phase_shifts_a.png', dpi=150)
print("Saved phase_shifts_a.png")

# Plot 2: Differential cross section at representative energies
theta = np.linspace(0.01, np.pi, 500)
E_reps = [5.0, 10.0, 15.0, 25.0]

fig2, ax2 = plt.subplots()
for E_rep in E_reps:
    ie = np.argmin(np.abs(energies - E_rep))
    k = np.sqrt(energies[ie] / hbar2_over_2m)

    # Collect phase shifts at this energy for all partial waves
    deltas_at_E = [all_deltas[ell][ie] for ell in range(ell_max_global + 1)]

    dsigma = differential_cross_section(theta, k, deltas_at_E)
    ax2.semilogy(np.degrees(theta), dsigma,
                 label=f'E = {energies[ie]:.1f} MeV')

ax2.set_xlabel(r'$\theta$ (degrees)')
ax2.set_ylabel(r'd$\sigma$/d$\Omega$ (fm$^2$/sr)')
ax2.set_title(r'Differential cross section: nucleon-$^{16}$O')
ax2.legend()
fig2.tight_layout()
fig2.savefig('diff_cross_section_a.png', dpi=150)
print("Saved diff_cross_section_a.png")

# Plot 3: Convergence check at E = 25 MeV
ie_25 = np.argmin(np.abs(energies - 25.0))
k_25 = np.sqrt(energies[ie_25] / hbar2_over_2m)

sigma_vs_lmax = []
for lmax in range(ell_max_global + 1):
    deltas_trunc = [all_deltas[ell][ie_25] for ell in range(lmax + 1)]
    sigma_vs_lmax.append(total_cross_section(k_25, deltas_trunc))

fig3, ax3 = plt.subplots()
ax3.plot(range(ell_max_global + 1), sigma_vs_lmax, 'o-')
ax3.set_xlabel(r'$\ell_{\max}$')
ax3.set_ylabel(r'$\sigma_{\mathrm{total}}$ (fm$^2$)')
ax3.set_title(r'Partial wave convergence at $E = 25$ MeV')
fig3.tight_layout()
fig3.savefig('convergence_a.png', dpi=150)
print("Saved convergence_a.png")

print("\nDone. Plots Saved.")
