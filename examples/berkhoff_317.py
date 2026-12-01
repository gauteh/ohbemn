"""The harbor of Fig. 3.17 in Berkhoff (1976).

The walls are partially reflecting (R = 0.5), except two rectangular
structures extending into the harbor, which are fully reflecting
(dphi/dn = 0). The incident plane wave, from 30 deg east of north, enters
through the opening at the top, where the scattered field radiates out,
d(phi - phi_i)/dn = ik (phi - phi_i). The geometry is digitised from the figure.

    python berkhoff_317.py
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import shapely

import ohbemn as oh

oh.style_plots()

polygon = shapely.from_wkt((Path(__file__).parent / 'data/berkhoff_317.wkt').read_text())
region = oh.Region(*oh.region_from_polygon(polygon))
print("segments:", region.len())

T = 3.  # [s]
c, cg, k = oh.wave.wavec_interm(T=T, h=40.)
kx = -k / 2  # from 30 deg east of north
ky = -np.sqrt(k**2 - kx**2)

R = .5
alpha = oh.rcoeff.berkoff_partial_reflection(R)
print(f"{R=} -> {alpha=}")

y0 = 82.1  # the opening is above this

bc = region.boundary_condition()
bi = region.boundary_incidence()  # zero: the incident wave enters through the opening

centers = region.centers()
normals = region.normals()

for i in range(region.len()):
    x = centers[i, :]
    n = normals[i, :]

    if x[1] > y0:
        # Opening
        phi = oh.source.plane(kx, ky, *x)[0]
        bc.alpha[i] = -1j * k
        bc.beta[i] = 1.
        bc.f[i] = 1j * (kx * n[0] + ky * n[1] - k) * phi
    elif 36 <= i <= 46 or 98 <= i <= 108:
        # Fully reflecting structures
        bc.alpha[i] = 0.
        bc.beta[i] = 1.
        bc.f[i] = 0.
    else:
        # Partially reflecting walls
        bc.alpha[i] = alpha * k
        bc.beta[i] = 1.
        bc.f[i] = 0.

solution = oh.Solver(region).solve_boundary(oh.Interior, k, c, bc, bi)

# Field in the interior, points outside the harbor are left out
x = np.arange(0, 135, 1)
y = np.arange(0, 85, 1)
xx, yy = np.meshgrid(x, y)
ep = np.vstack((xx.ravel(), yy.ravel())).T
inside = shapely.contains_xy(polygon, ep[:, 0], ep[:, 1])

phi = np.full(len(ep), np.nan, dtype=complex)
phi[inside] = solution.solve_samples(np.zeros(inside.sum()), ep[inside]).phis
phi = phi.reshape(xx.shape)

fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(12, 4.5), constrained_layout=True)
for ax, u, title in ((ax1, phi.real, '$\\Re\\{\\varphi\\}$'), (ax2, np.abs(phi), '$|\\varphi|$')):
    region.plot(ax)
    im = ax.pcolormesh(xx, yy, u, vmin=-1, vmax=1)
    ax.set_aspect('equal')
    ax.set_title(title)
    ax.set_xlabel('x [m]')
ax1.set_ylabel('y [m]')
fig.colorbar(im, ax=[ax1, ax2], shrink=0.8, label='$\\Re\\{\\varphi\\}$, $|\\varphi|$')
plt.savefig(f'berkhoff_317-T{T:.1f}s_R{R:.1f}.png', dpi=150, bbox_inches='tight')
plt.show()
