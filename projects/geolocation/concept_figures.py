"""
Conceptual slide figures (16:9, same style as fabdem_figures.py). Schematic,
not data: no config needed.

    uv run python concept_figures.py --out DIR [--diameter 10]

Writes:
    concept1_footprint.png   where a single photon comes from inside the footprint
    concept2_geolocation.png along-track / cross-track geolocation error, and how
                             terrain slope turns it into a measurable height error
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch

from fabdem_figures import JOINT, BEAM, FIG, footnote, headline, save, slide_style
from pilot_review import GRID, INK, INK2, SURFACE

TRUE = '#8a8a86'          # true position / ALS reference (neutral grey)
BOX = dict(boxstyle='round,pad=0.15', fc=SURFACE, ec='none', alpha=0.9)


def arrow(ax, p0, p1, color=INK, lw=2.2, style='-|>', ms=18, ls='-', z=5):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color,
                                 lw=lw, linestyle=ls, zorder=z, shrinkA=0, shrinkB=0))


# --------------------------------------------------------------------------- #
# 1  single-footprint measurement uncertainty
# --------------------------------------------------------------------------- #

def concept1(out, D=10.0, n=400, seed=3):
    sig = D / 4                                   # 1/e^2 radius = 2 sigma
    rng = np.random.default_rng(seed)
    fig, (a, b) = plt.subplots(1, 2, figsize=FIG, gridspec_kw=dict(width_ratios=[1.25, 1]))
    headline(fig, 'A photon can come from anywhere in the ~10 m footprint',
             'ATLAS reports every photon at the footprint centre; the true return point '
             f'scatters with σ ≈ {sig:.1f} m per axis')

    # (a) cross-section of the Gaussian beam
    x = np.linspace(-1.6 * D / 2 - 1, 1.6 * D / 2 + 1, 400)
    I = np.exp(-x ** 2 / (2 * sig ** 2))
    a.fill_between(x, I, color=JOINT, alpha=0.12, lw=0)
    m = np.abs(x) <= sig
    a.fill_between(x[m], I[m], color=JOINT, alpha=0.25, lw=0)
    a.plot(x, I, color=JOINT, lw=2.5)
    a.axvline(0, color=INK, lw=1.5, ls='--')
    a.text(0.25, 1.05, 'reported location\n(footprint centre)', color=INK, fontsize=13, va='bottom')
    e2 = np.exp(-2)
    a.annotate('', (-D / 2, e2), (D / 2, e2),
               arrowprops=dict(arrowstyle='<|-|>', color=INK, lw=1.6, mutation_scale=16))
    a.text(0, e2 + 0.05, f'footprint diameter ≈ {D:.0f} m  (1/e² of peak)', ha='center',
           va='bottom', fontsize=13, color=INK, bbox=BOX)
    a.text(sig + 0.2, 0.72, f'±1σ = ±{sig:.1f} m\n68% of photons\n(per axis)', fontsize=12,
           color=INK2, va='center')
    # sample returns along the axis as a rug
    xs = rng.normal(0, sig, 120)
    a.plot(xs, np.full_like(xs, -0.06), '|', color=INK, ms=14, mew=1.2, alpha=0.6)
    a.text(x[0] + 0.2, -0.1, 'where individual photons returned', fontsize=12, color=INK2, va='top')
    a.set_xlim(x[0], x[-1]); a.set_ylim(-0.2, 1.28)
    a.set_xlabel('distance from footprint centre (m)')
    a.set_ylabel('relative laser energy\n= probability of a return')
    a.set_yticks([0, 0.5, 1])
    a.set_title('Gaussian beam: returns are most likely near the centre')

    # (b) map view
    L = D * 0.85
    g = np.linspace(-L, L, 300)
    X, Y = np.meshgrid(g, g)
    cmap = LinearSegmentedColormap.from_list('beam', [SURFACE, JOINT])
    b.imshow(np.exp(-(X ** 2 + Y ** 2) / (2 * sig ** 2)), extent=(-L, L, -L, L), origin='lower',
             cmap=cmap, vmin=0, vmax=1.15, interpolation='bilinear', zorder=0)
    b.add_patch(Circle((0, 0), D / 2, fill=False, ec=INK, lw=1.8, ls='--', zorder=3))
    p = rng.normal(0, sig, (n, 2))
    b.scatter(p[:, 0], p[:, 1], s=9, color=INK, alpha=0.55, lw=0, zorder=4)
    b.plot(0, 0, marker='+', ms=26, mew=3, color=BEAM, zorder=6)
    inside = np.mean(np.hypot(*p.T) <= D / 2)
    b.text(0, -D / 2 - 0.5, f'{D:.0f} m footprint: {100 * (1 - np.exp(-2)):.0f}% of returns inside',
           ha='center', va='top', fontsize=12, color=INK)
    b.text(D / 2 * 0.72, D / 2 * 0.95, 'reported\nlocation', color=BEAM, fontsize=13,
           ha='left', va='bottom', weight='bold')
    arrow(b, (D / 2 * 0.7, D / 2 * 0.92), (0.5, 0.5), color=BEAM, lw=1.8, ms=14)
    b.set_xlim(-L, L); b.set_ylim(-L, L); b.set_aspect('equal')
    b.grid(False)
    b.set_xlabel('along-track (m)'); b.set_ylabel('cross-track (m)')
    b.set_title(f'Map view: {n} simulated returns')

    footnote(fig, f'Schematic. Circular Gaussian beam with a {D:.0f} m 1/e² diameter, so σ = D/4 = '
                  f'{sig:.1f} m per axis (RMS radial ≈ {sig * np.sqrt(2):.1f} m).\nThis scatter is random '
                  'per photon and averages out over many photons. '
                  f'(Simulated share inside: {100 * inside:.0f}%.)')
    save(fig, out, 'concept1_footprint.png', top=0.80, bottom=0.17, left=0.085)


# --------------------------------------------------------------------------- #
# 2  along-track / cross-track geolocation error
# --------------------------------------------------------------------------- #

def concept2(out, D=10.0, at=6.0, xt=4.0):
    fig, (a, b) = plt.subplots(1, 2, figsize=FIG, gridspec_kw=dict(width_ratios=[1.5, 1]))
    headline(fig, 'Geolocation error: the whole track is shifted, along and across',
             'One systematic offset shared by every photon in a beam, split into '
             'along-track (AT) and cross-track (XT)')

    # (a) map view: true vs reported footprints along the track
    cx = np.arange(-15, 31, 15.0)
    a.axhline(0, color=TRUE, lw=2, zorder=1)
    a.axhline(xt, color=JOINT, lw=2, ls='--', zorder=1)
    for c in cx:
        a.add_patch(Circle((c, 0), D / 2, fc=TRUE, alpha=0.18, ec=TRUE, lw=1.5, zorder=2))
        a.add_patch(Circle((c + at, xt), D / 2, fill=False, ec=JOINT, lw=2, ls='--', zorder=3))
    c0 = 0.0
    a.plot(c0, 0, 'o', color=TRUE, ms=9, zorder=6)
    a.plot(c0 + at, xt, 'o', color=JOINT, ms=9, zorder=6)
    # decomposition
    arrow(a, (c0, 0), (c0 + at, 0), color=BEAM, lw=3)
    arrow(a, (c0 + at, 0), (c0 + at, xt), color=BEAM, lw=3)
    arrow(a, (c0, 0), (c0 + at, xt), color=INK, lw=2, ls=(0, (4, 3)))
    a.text(c0 + at / 2, -1.2, 'AT error', color=INK, ha='center', va='top', fontsize=14,
           weight='bold', bbox=BOX, zorder=7)
    a.text(c0 + at + 1.0, xt / 2 - 0.3, 'XT error', color=INK, ha='left', va='center', fontsize=14,
           weight='bold', bbox=BOX, zorder=7)
    a.text(-23, -5.6, 'true ground track', color=INK2, fontsize=13, va='top')
    a.text(-23, xt + 5.6, 'reported track', color=JOINT, fontsize=13, va='bottom', weight='bold')
    # direction of travel and sign convention
    arrow(a, (20, 15), (36, 15), color=INK, lw=2)
    a.text(28, 16, 'direction of travel  (+AT)', ha='center', va='bottom', fontsize=13, color=INK)
    arrow(a, (-25, 10), (-25, 17), color=INK, lw=2)
    a.text(-24, 17, '+XT (left of travel)', ha='left', va='center', fontsize=13, color=INK)
    a.set_xlim(-26, 41); a.set_ylim(-9, 20); a.set_aspect('equal')
    a.set_xlabel('along-track (m)'); a.set_ylabel('cross-track (m)')
    a.set_title('Map view (one beam)')

    # (b) profile: a horizontal shift shows up as a height error on slopes
    def terrain(x):
        return np.interp(x, [0, 22, 42, 70], [0, 0, 12, 12])
    rng = np.random.default_rng(1)
    xt_ = np.sort(rng.uniform(0, 70, 160))
    zt = terrain(xt_) + rng.normal(0, 0.35, len(xt_))
    xg = np.linspace(0, 70, 300)
    b.plot(xg, terrain(xg), color=TRUE, lw=3, label='ALS terrain (truth)')
    b.scatter(xt_ + at, zt, s=14, color=JOINT, lw=0, alpha=0.8, label='ICESat-2 photons, as reported',
              zorder=4)
    xs = 32.0
    arrow(b, (xs, terrain(xs)), (xs + at, terrain(xs)), color=BEAM, lw=2.5, ms=14)
    arrow(b, (xs + at, terrain(xs + at)), (xs + at, terrain(xs)), color=INK, lw=2, ms=14)
    b.text(xs - 1, terrain(xs) + 0.4, 'AT shift', color=INK, ha='right', va='bottom', fontsize=13,
           bbox=BOX)
    b.text(40.5, 3.2, 'height error =\nshift × tan(slope)',
           color=INK, ha='left', va='center', fontsize=13, weight='bold')
    b.text(2, -1.3, 'flat: shift is invisible', color=INK2, ha='left', va='top', fontsize=13)
    b.set_xlim(0, 70); b.set_ylim(-3, 16)
    b.set_xlabel('along-track (m)'); b.set_ylabel('height (m)')
    b.legend(loc='upper left', handlelength=1.2, markerscale=1.8)
    b.set_title('Why it is measurable: slopes')

    footnote(fig, 'Schematic, not to scale. Error = reported − true position; the correction is the '
                  'opposite shift.\nUnlike the per-photon footprint scatter, this offset is shared along '
                  'the beam, so it does not average out.')
    save(fig, out, 'concept2_geolocation.png', top=0.82, bottom=0.17, left=0.07)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True, help='output directory')
    ap.add_argument('--diameter', type=float, default=10.0, help='footprint 1/e^2 diameter (m)')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    slide_style()
    concept1(out, D=a.diameter)
    concept2(out, D=a.diameter)


if __name__ == '__main__':
    main()
