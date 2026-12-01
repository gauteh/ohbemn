"""Waves reflected by the rim of the Nazaré submarine canyon (one plane-wave component).

Only the shelf outside the canyon is solved (exterior problem). The canyon rim
is the 50 m depth contour. On the northern rim each segment gets the Robin
condition dphi/dn = alpha k phi on the total field, with

    alpha = i cos(theta) (1 - R) / (1 + R),

where R(theta) is the reflection coefficient of a straight depth step from d1
(shelf) to d2 (canyon) at the segment, computed by eigenfunction matching
(ohbemn.ohpy.step_reflection), and theta is the angle of incidence of the
incident wave. Segments not reached by the incident wave get the
grazing-incidence limit of alpha (theta = 90 deg). The western end of the
domain is closed by a straight line, where the scattered field radiates. On the
remaining segments (the head of the canyon and the southern rim) the total
field is zero. The incident plane wave is given on all segments, and the BEM
solves for the scattered field.

    python nazare_rim.py [T] [dir_from]     # default T = 12 s, from 285 deg
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import shapely
import matplotlib.pyplot as plt

import ohbemn as oh
from ohbemn.ohpy.step_reflection import solve_step

oh.style_plots()

data = Path(__file__).parent / 'data/nazare'

T = float(sys.argv[1]) if len(sys.argv) > 1 else 12.  # [s]
dfrom = float(sys.argv[2]) if len(sys.argv) > 2 else 285.  # direction from [deg]

# Rim (50 m contour), and the shelf (d1) and canyon (d2) depths along it
rim = xr.open_dataset(data / 'rim_50m.nc')
region = oh.Region(rim.vertices.values, rim.edges.values)
shelf = pd.read_csv(data / 'depth_shelf.csv', sep=r'\s+').drop_duplicates('x').sort_values('x')
talweg = pd.read_csv(data / 'depth_talweg.csv', sep=r'\s+', header=None,
                     names=['dist', 'x', 'y', 'elevation']).drop_duplicates('x').sort_values('x')


def depth(table, x):
    """Depth at the point of the table nearest in x."""
    return abs(table.elevation.values[np.abs(table.x.values - x).argmin()])


def on_rim(x):
    """The northern rim, from the western closure to the rocks at the head of the canyon."""
    return x[1] > 4382809 and 488773 < x[0] < 492460


centers = region.centers()
normals = region.normals()  # into the fluid (the shelf)
xwest = region.vertices()[:, 0].min()

# The BEM wave number from the median shelf depth along the rim
d1bem = np.median([depth(shelf, x[0]) for x in centers if on_rim(x)])
c1, cg1, k1 = oh.wave.wavec_interm(T, d1bem)

dto = oh.rcoeff.flipdir_rad(np.deg2rad(dfrom))  # direction to
akx, aky, _ = oh.rcoeff.dir_to_k_incidence(np.rad2deg(dto))
kvec = np.array([akx, aky]) * k1
khat = kvec / k1
print(f"{T=} s, from {dfrom} deg, d1 = {d1bem:.1f} m, k1 = {k1:.4f} 1/m, segments: {region.len()}")

bc = region.boundary_condition()
bi = region.boundary_incidence()

for i in range(region.len()):
    x = centers[i, :]
    n = normals[i, :]

    # Incident plane wave and its normal derivative, on all segments
    phi = oh.source.plane(*kvec, *x)[0]
    v = 1j * (n @ kvec) * phi
    bi.phi[i] = phi
    bi.v[i] = v

    if np.isclose(x[0], xwest, atol=1.):
        # Western closure: the scattered field radiates,
        # d(phi - phi_i)/dn + ik (phi - phi_i) = 0 with n into the fluid.
        bc.alpha[i], bc.beta[i], bc.f[i] = 1j * k1, 1., v + 1j * k1 * phi
    elif on_rim(x):
        # Angle of incidence, 90 deg on segments not reached by the incident
        # wave. alpha has a finite limit at 90 deg (R = -1), evaluated just below.
        theta = min(np.arccos(np.clip(-(n @ khat), 0, 1)), np.deg2rad(89.9))
        R = solve_step(2 * np.pi / T, depth(shelf, x[0]), depth(talweg, x[0]), theta)['R']
        alpha = 1j * np.cos(theta) * (1 - R) / (1 + R)
        bc.alpha[i], bc.beta[i], bc.f[i] = alpha * k1, 1., 0.
    else:
        # Head of the canyon and the southern rim: total field is zero
        bc.alpha[i], bc.beta[i], bc.f[i] = 1., 0., 0.

solution = oh.Solver(region).solve_boundary(oh.Orientation.Exterior, k1, c1, bc, bi)

# Field on the shelf north of the canyon. Points closer than 5 m to the
# boundary are left out (near-singular integrals).
x = np.arange(487500, 493000, 20.)
y = np.arange(4382809, 4384949, 20.)
xx, yy = np.meshgrid(x, y)
ep = np.vstack((xx.ravel(), yy.ravel())).T
poly = shapely.Polygon(region.vertices())
pts = shapely.points(ep)
keep = ~shapely.contains(poly, pts) & (shapely.distance(poly.exterior, pts) > 5.)

scattered = np.full(len(ep), np.nan, dtype=complex)
scattered[keep] = solution.solve_samples(np.zeros(keep.sum()), ep[keep]).phis
incident = oh.source.plane(*kvec, ep[:, 0], ep[:, 1])
total = (incident + scattered).reshape(xx.shape)
scattered = scattered.reshape(xx.shape)

fig, (ax1, ax2) = plt.subplots(nrows=2, figsize=(8, 7), sharex=True, constrained_layout=True)
for ax, u, title in ((ax1, total, '(a) Total field'),
                     (ax2, scattered, '(b) Scattered field, $\\varphi - \\varphi_i$')):
    im = ax.pcolormesh(xx, yy, np.abs(u), vmin=0, vmax=2)
    ax.plot(*np.vstack([region.vertices(), region.vertices()[:1]]).T, 'r', lw=1)
    ax.set_aspect('equal')
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    ax.set_title(title)
    ax.set_ylabel('Northing [m]')
ax2.set_xlabel('Easting [m]')
fig.colorbar(im, ax=[ax1, ax2], shrink=0.8, label='$|\\varphi|$')
plt.savefig(f'nazare_rim-T{T:g}s_from{dfrom:g}.png', dpi=150, bbox_inches='tight')
plt.show()
