"""
Slide figures for the FABDEM geolocation test (16:9, large type), from the
outputs of fabdem_offsets.py (run `all`, `fullgranule`, `review`, `review_full`
first).

    uv run python fabdem_figures.py --config CFG

Writes <work_dir>/fabdem/review/slides/slide{1..6}_*.png:
    1  same 20 km passes: 1 m DTM averaged to 30 m vs FABDEM (scatter)
    2  RMSE vs window length, 2 km ... whole granule, joint and per beam
    3  whole granule: no correction vs joint vs per-beam vs steep open ground
    4  per-beam whole-granule FABDEM shift vs ALS (scatter)
    5  each beam's offset from its granule mean, ALS vs FABDEM
    6  cross-track per granule: beam pattern right, granule level wrong
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phoreal.config import load_config
from pilot_review import GRID, INK, INK2, SURFACE

JOINT, BEAM = '#2a78d6', '#eb6834'      # validated pair (light surface)
FIG = (13.33, 7.5)


def slide_style():
    plt.rcParams.update({
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
        'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'axes.titlecolor': INK,
        'axes.titlesize': 17, 'axes.labelsize': 15, 'xtick.color': INK2, 'ytick.color': INK2,
        'xtick.labelsize': 13, 'ytick.labelsize': 13, 'axes.grid': True, 'grid.color': GRID,
        'grid.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False,
        'legend.frameon': False, 'legend.fontsize': 13, 'font.size': 14,
        'axes.titlelocation': 'left', 'axes.titlepad': 10, 'axes.axisbelow': True,
    })


def headline(fig, title, sub=None):
    fig.text(0.012, 0.975, title, ha='left', va='top', fontsize=22, color=INK, weight='bold')
    if sub:
        fig.text(0.012, 0.915, sub, ha='left', va='top', fontsize=15, color=INK2)


def footnote(fig, text):
    fig.text(0.012, 0.012, text, ha='left', va='bottom', fontsize=11, color=INK2)


def save(fig, out, name, top=0.84, bottom=0.12, left=0.07):
    fig.subplots_adjust(left=left, right=0.98, top=top, bottom=bottom, wspace=0.18)
    fig.savefig(out / name, dpi=200)
    plt.close(fig)
    print('wrote', out / name)


def rmse(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else np.nan


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #

def load(work):
    F = work / 'fabdem'
    passes = pd.read_parquet(work / 'offsets' / 'pass_refit' / 'passes.parquet')
    passes = passes[~passes.m1_boundary_hit & passes.m1_corr_at.notna()]
    b = pd.read_parquet(work / 'offsets' / 'pass_refit' / 'beams.parquet')
    b = b[~b.solo_boundary & b.solo_corr_at.notna() & b.pass_id.isin(passes.pass_id)]
    b = b.merge(passes[['pass_id', 'granule_03']], on='pass_id')
    # ALS per-beam shift averaged over the granule's Poland passes (photon-weighted)
    als = (b.groupby(['granule_03', 'gt'])
           .apply(lambda d: pd.Series(dict(als_at=np.average(d.solo_corr_at, weights=d.n_photons),
                                           als_xt=np.average(d.solo_corr_xt, weights=d.n_photons),
                                           beam_type=d.beam_type.iloc[0], spot=int(d.spot.iloc[0]))),
                  include_groups=False).reset_index())
    w = pd.read_parquet(F / 'fullgranule.parquet')
    return dict(F=F, R=F / 'review', als=als, w=w,
                t2=pd.read_csv(F / 'review' / 'stage2_sweep.csv'),
                t3=pd.read_csv(F / 'review' / 'stage3_fullgranule.csv'),
                m=pd.read_parquet(F / 'matched_passes.parquet').merge(
                    passes[['pass_id', 'm1_corr_at', 'm1_corr_xt']].add_prefix('als_'),
                    left_on='pass_id', right_on='als_pass_id'))


def beams_full(D, filt='none'):
    """Per beam: ALS mean, per-beam FABDEM and joint FABDEM shift (whole granule)."""
    w = D['w'][(D['w']['filter'] == filt) & (D['w'].window == 'full')]
    j = w[w.fit == 'joint'].set_index('granule_03')[['corr_at', 'corr_xt']] \
        .rename(columns={'corr_at': 'j_at', 'corr_xt': 'j_xt'})
    s = w[w.fit == 'solo'].rename(columns={'corr_at': 's_at', 'corr_xt': 's_xt'})
    s = s.assign(s_bnd=s.boundary_hit.astype(bool))[['granule_03', 'gt', 's_at', 's_xt', 's_bnd']]
    d = D['als'].merge(s, on=['granule_03', 'gt']).join(j, on='granule_03')
    return d


# --------------------------------------------------------------------------- #
# slides
# --------------------------------------------------------------------------- #

def slide1(D, out):
    m = D['m']
    fig, axes = plt.subplots(1, 2, figsize=FIG)
    for ax, comp, name in zip(axes, ['at', 'xt'], ['Along-track', 'Cross-track']):
        for surf, col, lab in [('dtm30', INK2, '1 m ALS DTM averaged to 30 m'), ('fabdem', JOINT, 'FABDEM (30 m)')]:
            g = m[(m.surface == surf) & ~m.m1_boundary_hit.astype(bool)]
            r = rmse(g[f'm1_corr_{comp}'] - g[f'als_m1_corr_{comp}'])
            ax.scatter(g[f'als_m1_corr_{comp}'], g[f'm1_corr_{comp}'], s=46, color=col, alpha=0.75,
                       edgecolor=SURFACE, lw=0.8, label=f'{lab}  (RMSE {r:.1f} m)', zorder=3)
        ax.plot([-10, 10], [-10, 10], color=INK, lw=1, zorder=2)
        ax.text(7.4, 8.6, '1:1', color=INK2, fontsize=13)
        ax.set_xlim(-10, 10); ax.set_ylim(-10, 10); ax.set_aspect('equal')
        ax.set_xlabel('shift from the 1 m ALS DTM (m)')
        ax.set_title(name)
        ax.legend(loc='upper left', fontsize=12, handletextpad=0.2)
    axes[0].set_ylabel('shift from the 30 m surface (m)')
    bnd = m.groupby('surface').m1_boundary_hit.mean()
    headline(fig, 'At 20 km, the 30 m resolution is not the problem; FABDEM\'s heights are',
             'Same ICESat-2 ground photons, same 20 km passes (106), joint fit over all beams')
    footnote(fig, f"Fits that hit the ±10 m search limit are not shown: FABDEM {bnd.get('fabdem', 0):.0%}, "
                  f"30 m DTM {bnd.get('dtm30', 0):.0%}.  10 granules over Poland.")
    save(fig, out, 'slide1_resolution_vs_fabdem.png')


def slide2(D, out):
    t2 = D['t2'][D['t2'].score == 'average'].copy()
    t3 = D['t3'][(D['t3'].score == 'average') & (D['t3']['filter'] == 'none')]
    span3 = D['w'][(D['w'].fit == 'joint') & (D['w']['filter'] == 'none')].groupby('window').span_km.median()
    fig, axes = plt.subplots(1, 2, figsize=FIG, sharey=True)
    for ax, comp, name in zip(axes, ['at', 'xt'], ['Along-track', 'Cross-track']):
        for fit, col, lab in [('joint', JOINT, 'one shift for all beams'), ('solo', BEAM, 'one shift per beam')]:
            for corr, ls, lw, mk in [('False', '-', 2.6, 'o'), ('no correction', ':', 1.8, None)]:
                a = t2[(t2.fit == fit) & (t2.corrected == corr)].copy()
                a['x'] = a.span_km
                b3 = t3[(t3.fit == fit) & (t3.corrected == corr) & t3.window.isin(['third_with_poland', 'full'])].copy()
                b3['x'] = b3.window.map({'third_with_poland': span3['third1'], 'full': span3['full']})
                d = pd.concat([a[['x', f'rmse_{comp}']], b3[['x', f'rmse_{comp}']]]).sort_values('x')
                ax.plot(d.x, d[f'rmse_{comp}'], ls, color=col, lw=lw, marker=mk, ms=8,
                        mec=SURFACE, mew=1.2,
                        label=f'FABDEM, {lab}' if corr == 'False' else f'no correction (same {"beams" if fit == "solo" else "windows"})')
        ax.set_xscale('log')
        ticks = [2, 5, 20, 50, 200, 470, 1200, 3600]
        ax.set_xticks(ticks, ['2', '5', '20', '50', '200', 'Poland\n~470', 'third\n~1,200', 'granule\n~3,600'])
        ax.minorticks_off()
        ax.axvspan(1000, 5000, color=GRID, alpha=0.45, lw=0, zorder=0)
        ax.set_xlim(1.6, 5000); ax.set_ylim(0, 6)
        ax.set_xlabel('window length (km)')
        ax.set_title(name)
    axes[0].set_ylabel('RMSE of FABDEM shift − ALS shift (m)')
    axes[0].text(1100, 5.55, 'beyond the ALS\n(full granule)', fontsize=12, color=INK2, va='top')
    axes[1].legend(loc='upper right', fontsize=12)
    headline(fig, 'Longer windows help, but only whole granules beat no correction',
             'and only along-track. FABDEM shift vs the ALS shift averaged over the window (granule: its Poland passes)')
    bf = t2[(t2.fit == 'joint') & (t2.corrected == 'False')].set_index('L').boundary_frac
    footnote(fig, f"Fits at the ±10 m search limit excluded: {bf.get('2', np.nan):.0%} of joint fits at 2 km, "
                  f"{bf.get('20', np.nan):.0%} at 20 km, 0% from 200 km.  10 granules.")
    save(fig, out, 'slide2_window_length.png', bottom=0.17)


def slide3(D, out):
    d = beams_full(D, 'none')
    ok = ~d.s_bnd
    ds = beams_full(D, 'steep_open')
    oks = ~ds.s_bnd
    rows = [('No correction', -d.als_at, -d.als_xt, INK2),
            ('FABDEM, one shift\nfor all beams', d.j_at - d.als_at, d.j_xt - d.als_xt, JOINT),
            ('FABDEM, one shift\nper beam', (d.s_at - d.als_at)[ok], (d.s_xt - d.als_xt)[ok], BEAM),
            ('FABDEM per beam,\nsteep open ground only', (ds.s_at - ds.als_at)[oks], (ds.s_xt - ds.als_xt)[oks], '#b9b8b3')]
    fig, axes = plt.subplots(1, 2, figsize=FIG, sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, k, name in zip(axes, [1, 2], ['Along-track', 'Cross-track']):
        vals = [rmse(r[k]) for r in rows]
        ax.barh(y, vals, height=0.62, color=[r[3] for r in rows], edgecolor=SURFACE, lw=2)
        for yi, v in zip(y, vals):
            ax.text(v + 0.06, yi, f'{v:.2f} m', va='center', fontsize=15, color=INK)
        ax.set_xlim(0, 5); ax.set_title(name); ax.grid(axis='y', visible=False)
        ax.set_xlabel('RMSE vs each beam\'s ALS shift (m)')
    axes[0].set_yticks(y, [r[0] for r in rows], fontsize=14)
    headline(fig, 'Whole granule, one shift per beam: along-track within 0.9 m of ALS',
             f'{len(d)} beams in 10 granules; reference = each beam\'s ALS shift averaged over its Poland passes')
    footnote(fig, f'Steep open ground = FABDEM slope ≥ 10° and < 5% ATL08 canopy photons per 100 m: about 0.2% of '
                  f'ground photons;\n{(~oks).sum()} of {len(ds)} of those per-beam fits hit the ±10 m limit and are excluded.')
    save(fig, out, 'slide3_whole_granule_methods.png', left=0.235, bottom=0.2)


def slide4(D, out):
    d = beams_full(D, 'none')
    d = d[~d.s_bnd]
    fig, axes = plt.subplots(1, 2, figsize=FIG)
    for ax, comp, name in zip(axes, ['at', 'xt'], ['Along-track', 'Cross-track']):
        r, rr = rmse(d[f's_{comp}'] - d[f'als_{comp}']), np.corrcoef(d[f'als_{comp}'], d[f's_{comp}'])[0, 1]
        for bt, mk in [('strong', 'o'), ('weak', 'D')]:
            g = d[d.beam_type == bt]
            ax.scatter(g[f'als_{comp}'], g[f's_{comp}'], s=70 if bt == 'strong' else 52, marker=mk,
                       color=BEAM, alpha=0.85 if bt == 'strong' else 0.55, edgecolor=SURFACE, lw=0.8,
                       label=f'{bt} beams', zorder=3)
        ax.plot([-8, 8], [-8, 8], color=INK, lw=1)
        ax.set_xlim(-8, 8); ax.set_ylim(-8, 8); ax.set_aspect('equal')
        ax.text(-7.5, 7.4, f'RMSE {r:.2f} m\nr = {rr:.2f}', fontsize=15, color=INK, va='top')
        ax.set_xlabel('ALS shift, mean of Poland passes (m)')
        ax.set_title(name)
    axes[0].set_ylabel('FABDEM shift, whole granule (m)')
    axes[1].legend(loc='lower right')
    headline(fig, 'Per beam, whole granule: along-track follows ALS, cross-track does not',
             f'{len(d)} beams in 10 granules, each fitted on its own to FABDEM over ~3,600 km')
    save(fig, out, 'slide4_beam_scatter.png')


def slide5(D, out):
    d = beams_full(D, 'none')
    d = d[~d.s_bnd].copy()
    fig, axes = plt.subplots(1, 2, figsize=FIG)
    for ax, comp, name in zip(axes, ['at', 'xt'], ['Along-track', 'Cross-track']):
        a = d[f'als_{comp}'] - d.groupby('granule_03')[f'als_{comp}'].transform('mean')
        f = d[f's_{comp}'] - d.groupby('granule_03')[f's_{comp}'].transform('mean')
        ax.scatter(a, f, s=70, color=BEAM, alpha=0.85, edgecolor=SURFACE, lw=0.8, zorder=3)
        ax.plot([-5, 5], [-5, 5], color=INK, lw=1)
        ax.set_xlim(-5, 5); ax.set_ylim(-5, 5); ax.set_aspect('equal')
        ax.text(-4.7, 4.6, f'r = {np.corrcoef(a, f)[0, 1]:.2f}\nRMSE {rmse(f - a):.2f} m\n'
                           f'ALS spread {a.std():.2f} m', fontsize=15, color=INK, va='top')
        ax.set_xlabel('ALS: beam shift − granule mean (m)')
        ax.set_title(name)
    axes[0].set_ylabel('FABDEM: beam shift − granule mean (m)')
    headline(fig, 'FABDEM recovers how the beams differ from each other, in both directions',
             'Each beam\'s shift relative to the mean of its granule\'s beams (whole-granule per-beam fits)')
    footnote(fig, 'So the cross-track miss is one offset shared by all beams of a granule, not beam noise.')
    save(fig, out, 'slide5_beam_deviations.png')


def slide6(D, out):
    d = beams_full(D, 'none')
    d = d[~d.s_bnd]
    gs = sorted(d.granule_03.unique(), key=lambda g: g.split('_')[2])
    fig, axes = plt.subplots(2, 5, figsize=FIG, sharex=True, sharey=True)
    for ax, g in zip(axes.ravel(), gs):
        e = d[d.granule_03 == g].sort_values('spot')
        ax.plot(e.spot, e.als_xt, '-o', color=INK2, lw=1.8, ms=7, mfc=SURFACE, mew=1.6, label='ALS')
        ax.plot(e.spot, e.s_xt, '-o', color=BEAM, lw=2.2, ms=7, mec=SURFACE, label='FABDEM')
        off = (e.s_xt - e.als_xt).mean()
        ax.set_title(f"{g.split('_')[2][:8]}   offset {off:+.1f} m", fontsize=13)
        ax.set_xticks(range(1, 7)); ax.set_ylim(-8, 8)
    for ax in axes[:, 0]:
        ax.set_ylabel('cross-track shift (m)', fontsize=13)
    for ax in axes[1]:
        ax.set_xlabel('spot', fontsize=13)
    axes[0, 0].legend(loc='lower left', fontsize=12)
    headline(fig, 'Cross-track: right shape across the beams, wrong level per granule',
             'Each panel is one granule (date); per-beam whole-granule FABDEM fit vs ALS mean of Poland passes')
    fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.09, wspace=0.12, hspace=0.32)
    fig.savefig(out / 'slide6_granule_xt.png', dpi=200)
    plt.close(fig)
    print('wrote', out / 'slide6_granule_xt.png')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    args = ap.parse_args()
    D = load(Path(load_config(args.config)['work_dir']))
    out = D['R'] / 'slides'
    out.mkdir(parents=True, exist_ok=True)
    slide_style()
    for f in (slide1, slide2, slide3, slide4, slide5, slide6):
        f(D, out)


if __name__ == '__main__':
    main()
