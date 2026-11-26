"""
Reflection coefficient R of a vertical depth step, by eigenfunction matching,
and the coefficient alpha of the rim condition  dphi/dn - alpha k1 phi = 0
(paper Sect. 2.5 and Appendix A). Region 1 (depth d1) is solved, region 2
(depth d2) is not; n points from region 1 into region 2. Time factor exp(-i omega t).

    out = solve_step(omega, d1, d2, gamma)     # gamma in radians
    out["R"], out["alpha"]

For the coupled BEM, the junction matrix of the step (both regions solved):

    M = junction_matrix(omega, d1, d2)          # [phi2, dphi2/dm] = M [phi1, dphi1/dm]
"""
import numpy as np


# ---------------------------------------------------------------- dispersion roots
def wavenumber(nu, d):
    """Propagating root k of  k tanh(k d) = nu,  nu = omega^2/g."""
    x = nu * d
    y = x / (1.0 - np.exp(-x ** 1.25)) ** 0.4          # Guo (2002), within 1 %
    for _ in range(50):                                 # Newton on y tanh y = x
        t = np.tanh(y)
        dy = (y * t - x) / (t + y * (1.0 - t * t))
        y -= dy
        if abs(dy) < 1e-15 * y:
            break
    return y / d


def evanescent_roots(nu, d, N):
    """kappa_n, n = 1..N, of  kappa tan(kappa d) = -nu,  (n-1/2) pi < kappa_n d < n pi.
    With kappa_n d = n pi - y, y in (0, pi/2) solves (n pi - y) tan y = nu d,
    whose left side increases with y: safeguarded Newton, all n at once."""
    if N == 0:
        return np.zeros(0)
    x = nu * d
    npi = np.pi * np.arange(1, N + 1)
    lo, hi = np.arctan(x / npi), np.full(N, 0.5 * np.pi)
    y = lo.copy()
    for _ in range(100):
        t = np.tan(y)
        h = (npi - y) * t - x
        lo, hi = np.where(h < 0, y, lo), np.where(h > 0, y, hi)
        ynew = y - h / (-t + (npi - y) * (1.0 + t * t))
        ynew = np.where((ynew <= lo) | (ynew >= hi), 0.5 * (lo + hi), ynew)
        done = np.max(np.abs(ynew - y)) < 1e-15
        y = ynew
        if done:
            break
    return (npi - y) / d


# ---------------------------------------------------------------- one region
def region(nu, d, dstar, N):
    """Quantities of one region for modes m = 0..N (m = 0 propagating, kappa_0 = i k):
       kap2  kappa_m^2  (= -k^2 for m = 0)
       Nm    int_{-d}^0 Z_m^2 dz
       S     kappa_m sin(kappa_m (d - d*)) / cos(kappa_m d)
       sec   1 / cos(kappa_m d)
    The m = 0 entries are written with exponentials so that large k d cannot overflow."""
    k = wavenumber(nu, d)
    kap = evanescent_roots(nu, d, N)
    D = d - dstar
    e = np.exp(-2 * k * d)
    sech = 2 * np.exp(-k * d) / (1 + e)
    kap2 = np.concatenate([[-k ** 2], kap ** 2])
    Nm = np.concatenate([[np.tanh(k * d) / (2 * k) + 0.5 * d * sech ** 2],
                         (d * (kap ** 2 + nu ** 2) - nu) / (2 * kap ** 2)])
    S0 = -k * np.exp(-k * (d + D)) * np.expm1(2 * k * D) / (1 + e)      # -k sinh(kD)/cosh(kd)
    S = np.concatenate([[S0], kap * np.sin(kap * D) / np.cos(kap * d)])
    sec = np.concatenate([[sech], 1 / np.cos(kap * d)])
    return dict(k=k, kap2=kap2, Nm=Nm, S=S, sec=sec)


def overlaps(r1, r2, shallow_norms):
    """I[m, n] = int_{-d*}^0 Z_m^(1) Z_n^(2) dz
              = [S^(2)_n sec^(1)_m - S^(1)_m sec^(2)_n] / (kappa1_m^2 - kappa2_n^2).
    Where two roots coincide the profiles are equal on -d*<z<0 and I is a norm."""
    den = r1["kap2"][:, None] - r2["kap2"][None, :]
    num = r2["S"][None, :] * r1["sec"][:, None] - r1["S"][:, None] * r2["sec"][None, :]
    scale = np.maximum(np.abs(r1["kap2"][:, None]), np.abs(r2["kap2"][None, :]))
    same = np.abs(den) < 1e-10 * scale
    with np.errstate(divide="ignore", invalid="ignore"):
        I = np.where(same, shallow_norms, num / den)
    return I


def csqrt_up(z):
    """Square root with Im >= 0 (outgoing or decaying wave)."""
    s = np.sqrt(complex(z))
    return -s if s.imag < 0 else s


# ---------------------------------------------------------------- the matching problem
def _matching(omega, d1, d2, ky, N=100, g=9.81):
    """Matching at a step with tangential wavenumber ky, for two incoming waves:
    unit wave from region 1 (gives R, T) and unit wave from region 2 (gives R2, T2).
    N = number of evanescent modes on each side."""
    nu = omega ** 2 / g
    dstar = min(d1, d2)
    r1, r2 = region(nu, d1, dstar, N), region(nu, d2, dstar, N)
    k1, k2 = r1["k"], r2["k"]
    kx, qx = csqrt_up(k1 ** 2 - ky ** 2), csqrt_up(k2 ** 2 - ky ** 2)
    p1 = np.sqrt(ky ** 2 + r1["kap2"][1:])              # decay constants p_n^(1), n >= 1
    p2 = np.sqrt(ky ** 2 + r2["kap2"][1:])              # decay constants p_n^(2), n >= 1
    N1, N2 = r1["Nm"], r2["Nm"]
    if d1 <= d2:
        shallow = np.repeat(N1[:, None], N + 1, axis=1)  # coincident roots: norm of region 1
    else:
        shallow = np.repeat(N2[None, :], N + 1, axis=0)  # coincident roots: norm of region 2
    I = overlaps(r1, r2, shallow)

    # unknowns c = [R, B_1..B_N, T, C_1..C_N]; right-hand sides for a unit incoming
    # wave from region 1 (b1) and from region 2 (b2)
    n = 2 * N + 2
    iR, iT = 0, N + 1
    M = np.zeros((n, n), dtype=complex)
    b1 = np.zeros(n, dtype=complex)
    b2 = np.zeros(n, dtype=complex)
    for m in range(N + 1):
        P, V = m, N + 1 + m                              # pressure row, velocity row
        d0 = 1.0 if m == 0 else 0.0
        if d1 <= d2:
            # pressure, projected on Z_m^(1)
            M[P, iR] = N1[m] * d0
            b1[P] = -N1[m] * d0
            b2[P] = I[m, 0]
            if m > 0:
                M[P, m] = N1[m]
            M[P, iT] = -I[m, 0]
            M[P, iT + 1:] = -I[m, 1:]
            # velocity, projected on Z_m^(2)
            M[V, iT] = N2[m] * 1j * qx * d0
            b2[V] = N2[m] * 1j * qx * d0
            if m > 0:
                M[V, iT + m] = -N2[m] * p2[m - 1]
            M[V, iR] = 1j * kx * I[0, m]
            b1[V] = 1j * kx * I[0, m]
            M[V, 1:N + 1] = -p1 * I[1:, m]
        else:
            # pressure, projected on Z_m^(2)
            M[P, iT] = N2[m] * d0
            b2[P] = -N2[m] * d0
            if m > 0:
                M[P, iT + m] = N2[m]
            M[P, iR] = -I[0, m]
            b1[P] = I[0, m]
            M[P, 1:N + 1] = -I[1:, m]
            # velocity, projected on Z_m^(1)
            M[V, iR] = -1j * kx * N1[m] * d0
            b1[V] = -1j * kx * N1[m] * d0
            b2[V] = -1j * qx * I[m, 0]
            if m > 0:
                M[V, m] = N1[m] * p1[m - 1]
            M[V, iT] = -1j * qx * I[m, 0]
            M[V, iT + 1:] = p2 * I[m, 1:]
    c1, c2 = np.linalg.solve(M, np.c_[b1, b2]).T
    return dict(R=c1[iR], T=c1[iT], R2=c2[iT], T2=c2[iR], B=c1[1:N + 1], C=c1[iT + 1:],
                N1=N1[0], N2=N2[0], k1=k1, k2=k2, kx=kx, ky=ky, qx=qx)


def solve_step(omega, d1, d2, gamma, N=100, g=9.81):
    """Plane wave of unit amplitude from region 1 at angle gamma (radians).
    Returns R, T, alpha (rim condition) and an energy check (should be 1)."""
    k1 = wavenumber(omega ** 2 / g, d1)
    s = _matching(omega, d1, d2, k1 * np.sin(gamma), N, g)
    R, T, kx, qx = s["R"], s["T"], s["kx"], s["qx"]
    alpha = 1j * np.cos(gamma) * (1 - R) / (1 + R)     # dphi/dn - alpha k1 phi = 0
    energy = abs(R) ** 2 + s["N2"] * qx.real / (s["N1"] * kx.real) * abs(T) ** 2 \
        if kx.real > 0 else np.nan
    return dict(R=R, T=T, alpha=alpha, energy=energy, B=s["B"], C=s["C"],
                k1=s["k1"], k2=s["k2"], kx=kx.real, ky=s["ky"], qx=qx)


def junction_matrix(omega, d1, d2, ky=0.0, N=100, g=9.81):
    """Junction matrix M of the step for the coupled BEM:
        [phi2, dphi2/dm] = M [phi1, dphi1/dm]   at the step,
    with phi the surface potential on each side and m the normal pointing from region 1
    into region 2. Built from R, T (wave from region 1) and R2, T2 (wave from region 2):
        M = V2 V1^-1,  V1 = [[1+R, T2], [i kx (1-R), -i kx T2]],
                       V2 = [[T, 1+R2], [i qx T, -i qx (1-R2)]].
    For long waves M tends to diag(1, d1/d2): M12 stays of the order of the depth, but its
    effect, M12 k, vanishes. M is real for real ky; ky = 0 is normal incidence."""
    s = _matching(omega, d1, d2, ky, N, g)
    kx, qx, R, T, R2, T2 = s["kx"], s["qx"], s["R"], s["T"], s["R2"], s["T2"]
    V1 = np.array([[1 + R, T2], [1j * kx * (1 - R), -1j * kx * T2]])
    V2 = np.array([[T, 1 + R2], [1j * qx * T, -1j * qx * (1 - R2)]])
    return (V2 @ np.linalg.inv(V1)).real if np.isreal(ky) else V2 @ np.linalg.inv(V1)


if __name__ == "__main__":
    # Nazare rim: shelf 20 m -> canyon 150 m, T = 12 s
    omega = 2 * np.pi / 12.0
    for gdeg in (0, 30, 50, 70):
        o = solve_step(omega, 20.0, 150.0, np.radians(gdeg))
        print(f"gamma = {gdeg:2d} deg:  |R| = {abs(o['R']):.3f},  "
              f"arg R = {np.degrees(np.angle(o['R'])):6.1f} deg,  alpha = {o['alpha']:.4f}")
    # Junction matrix, circular sill of Renardy (1983): 1600 m outside, 100 m over the sill
    omega = 2 * np.pi / 236.5
    print("M (1600 m -> 100 m, T = 236.5 s) =\n", junction_matrix(omega, 1600.0, 100.0))
