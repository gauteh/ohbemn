import numpy as np

g = 9.80665  # [m/s^2] standard gravity


def eta(phi, k, c):
    r"""
    Calculate surface elevation (eta) from the velocity potential (phi).

    From the dynamic boundary condition (linearized Bernoulli at the surface):

    .. math::

        \frac{\partial \varphi}{\partial t} + g \eta = 0

    With time dependence :math:`\exp(-i \omega t)`, so :math:`\partial/\partial t \to -i\omega`:

    .. math::

        \eta = \frac{i \omega}{g} \varphi
    """
    w = k * c
    return (1j * w / g * phi)


def phi(eta, k, c):
    """
    Calculate the velocity potential from wave height (eta). See :ref:`eta` for
    more.
    """
    w = k * c

    return g / (1j * w) * eta


def phi_depth(k, z, h):
    """
    Phi as a function of depth.
    """
    assert h > 0
    assert z > 0

    return np.cosh(k * (z + h)) / np.cosh(k * h)


def wavelength(c, f):
    return c / f


def wavelength_k(k):
    return 1 / k


def wavec_interm(T, h, g=g, N=200, prt=False):
    """
    Phase speed intermediate waters.

    Newton iterations (at most N) on k tanh(k h) = w^2 / g, started from Guo (2002). The fixed
    point iteration used earlier converges slowly for small kh.

    Returns:

        c:  phase speed [m/s]
        cg: group speed [m/s]
        k:  wave number [1/m]
    """
    scalar = np.isscalar(T)
    T = np.atleast_1d(T)
    assert np.all(h > 0)
    w = 2 * np.pi / T
    x = w**2 / g * h * np.ones_like(T, dtype=float)
    y = x / (1.0 - np.exp(-x**1.25))**0.4

    for n in range(N):
        if prt: print('.', end='', flush=True)
        t = np.tanh(y)
        dy = (y * t - x) / (t + y * (1.0 - t * t))
        y = y - dy
        if np.all(np.abs(dy) < 1e-14 * y):
            break

    k = y / h

    c = w / k
    kh = k * h

    # if np.isscalar(kh):
    #     if kh > 2 * np.pi:
    #         kh = 2 * np.pi
    # else:
    kh[kh > 2 * np.pi] = 2 * np.pi

    n = 0.5 * (1 + 2 * kh / np.sinh(2 * kh))
    cg = c * n

    if scalar:
        assert len(c) == 1
        c = c[0]
        cg = cg[0]
        k = k[0]

    return c, cg, k


def wavec_deep(T, g=9.82):
    """
    Phase speed (deep-water)

    Returns:

        c:  phase speed [m/s]
        cg: group speed [m/s]
        k:  wave number [1/m]
    """
    cp = g / (2 * np.pi) * T
    k = cp * T
    cg = cp / 2

    return cp, cg, k
