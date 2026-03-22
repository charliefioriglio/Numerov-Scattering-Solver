import numpy as np
from scipy.special import spherical_jn, spherical_yn, eval_legendre


# ---------------------------------------------------------------------------
# Numerov solver
# ---------------------------------------------------------------------------

def numerov(f_array, r_array, u0, u1):

    N = len(r_array)
    h = r_array[1] - r_array[0]
    h2 = h * h

    u = np.empty(N)
    u[0] = u0   # boundry condition
    u[1] = u1   # starting value

    for i in range(1, N - 1):   # Solve u''(r) + f(r)*u(r) = 0
        u[i + 1] = (
            2.0 * u[i] * (1.0 - 5.0 * h2 * f_array[i] / 12.0)
            - u[i - 1] * (1.0 + h2 * f_array[i - 1] / 12.0)
        ) / (1.0 + h2 * f_array[i + 1] / 12.0)

    return u


# ---------------------------------------------------------------------------
# Building f(r) array
# ---------------------------------------------------------------------------

def build_f_array(r_array, k_sq, V_func, hbar2_over_2mu, ell):
    # Construct f(r) = k^2 - V(r)/(hbar^2/(2mu)) - ell*(ell+1)/r^2
    # k_sq is k^2 = E / (hbar^2/(2mu))
    # ell is angular momentum quantum number

    f = np.empty_like(r_array)
    for i, r in enumerate(r_array):
        if r < 1e-15:
            f[i] = 0.0
        else:
            f[i] = k_sq - V_func(r) / hbar2_over_2mu - ell * (ell + 1) / r**2
    return f


# ---------------------------------------------------------------------------
# Phase shifts
# ---------------------------------------------------------------------------

def extract_phase_shift(u, r_array, k, ell, i1=None, i2=None):
    """
    Extract the phase shift by matching the Numerov
    wavefunction to free-particle solutions at two points outside
    the potential range

    i1, i2 are Indices of the two matching points (should be
    in the asymptotic region).
    If None the code uses points at 3/4 and
    end range of the grid
    """
    N = len(r_array)
    if i1 is None:
        i1 = 3 * N // 4
    if i2 is None:
        i2 = N - 5

    r1, r2 = r_array[i1], r_array[i2]
    K = u[i1] / u[i2]

    j1 = spherical_jn(ell, k * r1)
    j2 = spherical_jn(ell, k * r2)
    n1 = spherical_yn(ell, k * r1)
    n2 = spherical_yn(ell, k * r2)

    numer = K * r2 * j2 - r1 * j1
    denom = K * r2 * n2 - r1 * n1

    return np.arctan2(numer, denom)

def count_nodes(u, r_array, r_cut, f_array):
    n = 0
    for i in range(2, len(r_array)):
        if r_array[i] > r_cut:
            break
        # Only count nodes where both adjacent points are in the
        # classically allowed region (f > 0)
        if f_array[i] > 0 and f_array[i - 1] > 0:
            if u[i - 1] * u[i] < 0:
                n += 1
    return n


def compute_phase_shifts(energies, V_func, hbar2_over_2mu, ell, r_array,
                         r_pot_range=None):
    # Calculate phase shifts as a function of energy
    raw = np.empty(len(energies))
    h = r_array[1] - r_array[0]

    if r_pot_range is None:
        r_pot_range = r_array[-1] * 2.0 / 3.0

    for ie, E in enumerate(energies):
        k_sq = E / hbar2_over_2mu
        k = np.sqrt(k_sq)

        f = build_f_array(r_array, k_sq, V_func, hbar2_over_2mu, ell)
        u = numerov(f, r_array, 0.0, h ** (ell + 1))
        raw[ie] = extract_phase_shift(u, r_array, k, ell)

    deltas = np.unwrap(raw, period=np.pi)

    # Levinson correction: at the lowest energy, count interior nodes
    # in the classically allowed region to determine the number of
    # bound states, then shift so that delta(E_min) ~ n_bound * pi
    E0 = energies[0]
    k_sq_0 = E0 / hbar2_over_2mu
    f0 = build_f_array(r_array, k_sq_0, V_func, hbar2_over_2mu, ell)
    u0 = numerov(f0, r_array, 0.0, h ** (ell + 1))
    n_bound = count_nodes(u0, r_array, r_pot_range, f0)

    # The phase shift at E->0 should be n_bound * pi
    # Find the nearest multiple of pi to deltas[0] that equals n_bound * pi
    target = n_bound * np.pi
    shift = target - deltas[0]
    # Round shift to the nearest multiple of pi
    shift = round(shift / np.pi) * np.pi
    deltas += shift

    return deltas


# ---------------------------------------------------------------------------
# Differential cross section
# ---------------------------------------------------------------------------

def differential_cross_section(theta_array, k, deltas):
    # Compute d(sigma)/d(Omega) = |f(theta)|^2
    # f(theta) = (1/k) sum_l (2l+1) exp(i*delta_l) sin(delta_l) P_l(cos theta)
    cos_th = np.cos(theta_array)
    f_theta = np.zeros(len(theta_array), dtype=complex)

    for ell, d in enumerate(deltas):
        P = eval_legendre(ell, cos_th)
        f_theta += (2 * ell + 1) * np.exp(1j * d) * np.sin(d) * P

    f_theta /= k
    return np.abs(f_theta) ** 2


# ---------------------------------------------------------------------------
# Total cross section
# ---------------------------------------------------------------------------

def total_cross_section(k, deltas):
    # sigma_total = (4*pi/k^2) sum_l (2l+1) sin^2(delta_l)
    sigma = 0.0
    for ell, d in enumerate(deltas):
        sigma += (2 * ell + 1) * np.sin(d) ** 2
    return 4.0 * np.pi / k**2 * sigma


# ---------------------------------------------------------------------------
# Bound-state solver
# ---------------------------------------------------------------------------

def _u_at_rmax(E, V_func, hbar2_over_2mu, ell, r_array):
    # Return u(r_max) for a given (negative) trial energy
    h = r_array[1] - r_array[0]
    k_sq = E / hbar2_over_2mu  # negative for bound state
    f = build_f_array(r_array, k_sq, V_func, hbar2_over_2mu, ell)
    u = numerov(f, r_array, 0.0, h ** (ell + 1))
    return u[-1]


def find_bound_state(V_func, hbar2_over_2mu, E_low, E_high, r_array,
                     ell=0, tol=1e-6):
    # Use bisection to find where u changes sign. This idicates a bound state.
    u_low = _u_at_rmax(E_low, V_func, hbar2_over_2mu, ell, r_array)
    u_high = _u_at_rmax(E_high, V_func, hbar2_over_2mu, ell, r_array)

    if u_low * u_high > 0:
        raise ValueError(
            f"No sign change in [{E_low}, {E_high}]: "
            f"u(r_max) = {u_low:.3e}, {u_high:.3e}"
        )

    while abs(E_high - E_low) > tol:
        E_mid = 0.5 * (E_low + E_high)
        u_mid = _u_at_rmax(E_mid, V_func, hbar2_over_2mu, ell, r_array)
        if u_mid * u_low < 0:
            E_high = E_mid
            u_high = u_mid
        else:
            E_low = E_mid
            u_low = u_mid

    return 0.5 * (E_low + E_high)


# ---------------------------------------------------------------------------
# Plotting helper
# ---------------------------------------------------------------------------

def setup_plot_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.size': 14,
        'axes.labelsize': 16,
        'axes.titlesize': 16,
        'legend.fontsize': 11,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'figure.figsize': (8, 6),
        'lines.linewidth': 2,
        'axes.grid': False,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,
    })
