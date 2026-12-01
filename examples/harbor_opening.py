"""A rectangular harbor with an opening in the seaward wall (single slit).

The incident plane wave enters through the opening, and the scattered field
phi - phi_i radiates out through it, d(phi - phi_i)/dn = ik (phi - phi_i).
The other walls are partially reflecting with the reflection coefficient R
(Berkhoff, 1976). This is the set-up of the single-slit harbor in the OhBemn
paper (Hope et al.).

    python harbor_opening.py [R]     # default R = 0.7
"""
import sys

import numpy as np
import matplotlib.pyplot as plt

import ohbemn as oh
from ohbemn import Solver, Region, Orientation, wave, source
from ohbemn.ohpy import rcoeff

oh.style_plots()

T = 8.  # [s]
d = 40.  # [m]
c, cg, k = wave.wavec_interm(T, d)
print(f"wave length: {c * T:.1f} m")

# Reflection coefficient of the walls
R = float(sys.argv[1]) if len(sys.argv) > 1 else .7
alpha = rcoeff.berkoff_partial_reflection(R)
print(f"{R=} -> {alpha=}")

# 400 x 1000 m harbor, 512 segments along the top and bottom, 256 along the sides
region = Region.rectangle(400, 1000, 512, 256)
print("segments:", region.len())

# Opening, 24 m wide, centered in the seaward (bottom) wall
W = 24.
x0 = 200. - W / 2
x1 = x0 + W

bc = region.boundary_condition()
bi = region.boundary_incidence()  # zero: the incident wave enters through the opening

centers = region.centers()
normals = region.normals()

for i in range(region.len()):
    x = centers[i, :]
    n = normals[i, :]

    # Incident field, travelling in the y-direction
    phi = source.plane(0, k, *x)[0]

    if x[1] < 0.1 and x0 <= x[0] <= x1:
        # Opening
        bc.alpha[i] = -1j * k
        bc.beta[i] = 1.
        bc.f[i] = 1j * (k * n[1] - k) * phi
    else:
        # Partially reflecting wall. With alpha = -1j the wall is
        # radiating (absorbing) instead.
        bc.alpha[i] = alpha * k
        bc.beta[i] = 1.
        bc.f[i] = 0.

solution = Solver(region).solve_boundary(Orientation.Interior, k, c, bc, bi)

# Field in the interior
x = np.arange(0.01, 399.1, 5)
y = np.arange(0.01, 999.1, 5)
xx, yy = np.meshgrid(x, y)
ep = np.vstack((xx.ravel(), yy.ravel())).T
phi = solution.solve_samples(np.zeros(len(ep)), ep).phis.reshape(xx.shape)

fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(10, 9), constrained_layout=True)
for ax, u, title in ((ax1, phi.real, '$\\Re\\{\\varphi\\}$'), (ax2, np.abs(phi), '$|\\varphi|$')):
    region.plot(ax)
    im = ax.pcolormesh(xx, yy, u, vmin=-1, vmax=1)
    ax.set_aspect('equal')
    ax.set_xlim(-20, 420)
    ax.set_ylim(-20, 1020)
    ax.set_title(title)
    ax.set_xlabel('x [m]')
ax1.set_ylabel('y [m]')
fig.colorbar(im, ax=[ax1, ax2], shrink=0.8, label='$\\Re\\{\\varphi\\}$, $|\\varphi|$')
plt.savefig(f'harbor_opening_R{R:.1f}.png', dpi=150, bbox_inches='tight')
plt.show()
