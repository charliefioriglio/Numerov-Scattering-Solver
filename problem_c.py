"""
Problem C: Proton-proton strong interaction.

V(r) = [-h*exp(-x) - c2*exp(-4x) + c3*exp(-7x)] / x
where x = mu_y * r, h = 10.463 MeV, c2 = 1650.6 MeV, c3 = 6484.2 MeV
mu_y = 0.7 fm^-1, hbar^2/(2*mu) = 41.47 MeV fm^2

l = 0 only.  Phase shift starts positive, rises, then crosses zero.
Bonus: modify c2 to generate bound state at ~-2 MeV.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scattering import (
    compute_phase_shifts, find_bound_state,
    setup_plot_style, build_f_array, numerov, extract_phase_shift
)

# ---- Constants ----
h_pp = 10.463      # MeV
c2_orig = 1650.6   # MeV
c3 = 6484.2        # MeV
mu_y = 0.7         # fm^-1
hbar2_over_2mu = 41.47   # MeV fm^2


def V_pp(r, c2=c2_orig):
    x = mu_y * r
    if x < 1e-15:
        return 0.0
    return (-h_pp * np.exp(-x) - c2 * np.exp(-4 * x)
            + c3 * np.exp(-7 * x)) / x


def make_V_pp(c2_val):
    # Return a potential function with a specific c2
    def V(r):
        return V_pp(r, c2=c2_val)
    return V


# ---- Grid ----
h = 0.01       # fm
r_max = 25.0   # fm
r_array = np.arange(0.0, r_max + h / 2, h)

# ---- Phase shifts (original potential, l=0) ----
# Need to go high enough to see zero crossing.  Try up to 500 MeV first.
print("Computing l=0 phase shifts for original potential ...")
energies = np.linspace(0.1, 500.0, 500)
V_orig = make_V_pp(c2_orig)
deltas_orig = compute_phase_shifts(energies, V_orig, hbar2_over_2mu, 0, r_array)

# Check if zero crossing is visible
d_deg = np.degrees(deltas_orig)
crossings = np.where(np.diff(np.sign(d_deg)))[0]
if len(crossings) == 0:
    print("  Zero crossing not found up to 500 MeV.  Extending to 1000 MeV ...")
    energies = np.linspace(0.1, 1000.0, 1000)
    deltas_orig = compute_phase_shifts(energies, V_orig, hbar2_over_2mu, 0, r_array)
    d_deg = np.degrees(deltas_orig)
    crossings = np.where(np.diff(np.sign(d_deg)))[0]

if len(crossings) > 0:
    E_cross = energies[crossings[0]]
    print(f"  Zero crossing at E ~ {E_cross:.1f} MeV")
else:
    print("  WARNING: zero crossing not found.  Check energy range.")

# ---- Plot 1: Original phase shift ----
setup_plot_style()

fig1, ax1 = plt.subplots()
ax1.plot(energies, d_deg)
ax1.axhline(0, color='k', linewidth=0.5)
if len(crossings) > 0:
    ax1.axvline(E_cross, color='r', linewidth=0.8, linestyle='--',
                label=f'Zero crossing at {E_cross:.1f} MeV')
    ax1.legend()
ax1.set_xlabel('Energy (MeV)')
ax1.set_ylabel(r'$\delta_0$ (degrees)')
ax1.set_title(r'$\ell = 0$ phase shift: p-p strong interaction')
fig1.tight_layout()
fig1.savefig('phase_shift_c_original.png', dpi=150)
print("Saved phase_shift_c_original.png")

# ---- Find c2 that gives a bound state at ~-2 MeV ----
print("\nSearching for c2 that supports a bound state near -2 MeV ...")

# Use a longer grid for bound-state search
r_max_bs = 30.0
r_array_bs = np.arange(0.0, r_max_bs + h / 2, h)

target_E = -2.0

# Find two consecutive c2 values that cause a change is sign of (E_bound -E_target)
c2_below = None   # c2 where E_bound > target
c2_above = None   # c2 where E_bound < target
E_below = None
E_above = None

for factor in np.arange(1.05, 3.0, 0.05):
    c2_trial = c2_orig * factor
    V_trial = make_V_pp(c2_trial)
    try:
        E_bs = find_bound_state(V_trial, hbar2_over_2mu, -200.0, -0.001,
                                r_array_bs, ell=0, tol=0.01)
        print(f"  c2 = {c2_trial:.1f} (factor {factor:.2f}): "
              f"bound state at E = {E_bs:.2f} MeV")
        if E_bs > target_E:
            c2_below = c2_trial
            E_below = E_bs
        else:
            c2_above = c2_trial
            E_above = E_bs
            break
    except ValueError:
        c2_below = c2_trial
        E_below = 0.0

if c2_below is not None and c2_above is not None:
    print(f"\n  Bracketed: c2 in [{c2_below:.1f}, {c2_above:.1f}]")
    for _ in range(60):
        c2_mid = 0.5 * (c2_below + c2_above)
        V_mid = make_V_pp(c2_mid)
        try:
            E_bs = find_bound_state(V_mid, hbar2_over_2mu, -200.0, -0.001,
                                    r_array_bs, ell=0, tol=0.001)
            if E_bs < target_E:
                c2_above = c2_mid
                E_above = E_bs
            else:
                c2_below = c2_mid
                E_below = E_bs
        except ValueError:
            c2_below = c2_mid
            E_below = 0.0

        if abs(c2_above - c2_below) < 0.01:
            break

    c2_bound = 0.5 * (c2_below + c2_above)
    V_bound = make_V_pp(c2_bound)
    E_final = find_bound_state(V_bound, hbar2_over_2mu, -200.0, -0.001,
                               r_array_bs, ell=0, tol=0.0001)
    print(f"\n  Modified c2 = {c2_bound:.2f} MeV "
          f"(factor = {c2_bound/c2_orig:.4f})")
    print(f"  Bound state energy: E = {E_final:.4f} MeV")

    # Compute scattering phase shifts for modified potential
    print("\nComputing l=0 phase shifts for modified potential ...")
    deltas_mod = compute_phase_shifts(energies, V_bound,
                                      hbar2_over_2mu, 0, r_array)
    d_deg_mod = np.degrees(deltas_mod)

    # ---- Plot 2: Comparison ----
    fig2, ax2 = plt.subplots()
    ax2.plot(energies, d_deg, label=f'Original ($c_2 = {c2_orig}$)')
    ax2.plot(energies, d_deg_mod, '--',
             label=f'Modified ($c_2 = {c2_bound:.1f}$)')
    ax2.axhline(0, color='k', linewidth=0.5)
    ax2.axhline(180, color='gray', linewidth=0.5, linestyle=':')
    ax2.set_xlabel('Energy (MeV)')
    ax2.set_ylabel(r'$\delta_0$ (degrees)')
    ax2.set_title(r"$\ell = 0$ phase shift comparison (Levinson's theorem)")
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig('phase_shift_c_comparison.png', dpi=150)
    print("Saved phase_shift_c_comparison.png")
else:
    print("  Could not find c2 that generates a bound state.")

print("\nDone.")
