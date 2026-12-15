"""
Can FABDEM (30 m, global) stand in for the Poland 1 m ALS DTM when solving
ICESat-2 horizontal geolocation offsets? Test on a small set of granules.

Stages (subcommands, all with --config):
    pick      choose granules from the 500-granule run (stratified: orientation x
              asc/desc, southern uplands vs lowland), from existing tables only
    photons   ATL08 ground photons (quality 0) per beam with the ATL03 geoid
              (EGM2008), flagged where they were used against the ALS
    matched   stage 1: the joint-refit passes (<= 20 km, same photons as the ALS
              refit) fitted to FABDEM and to the 1 m DTM block-averaged to 30 m
              ("dtm30", isolates resolution from FABDEM's own errors)
    control   stage 0: FABDEM's own horizontal offset vs the 1 m DTM on 5 x 5 km
              patches (DTM points fitted to FABDEM)
    sweep     stage 2: window lengths 2 km ... whole Poland extent, all ground
              photons (not only where ALS exists), fitted to FABDEM
    download_full  whole ATL03 granules for the picked granules (earthaccess)
    fullgranule    stage 3: Poland part, thirds and the whole granule fitted to
              FABDEM, unfiltered and on steep (FABDEM slope >= steep_deg) open
              ground (100 m ATL08 canopy fraction < open_canopy_frac)
    review_full    stage 3 tables and figure
    all       photons + control + matched + sweep
    review    tables and figures in <work_dir>/fabdem/review/

Conventions: shifts are corrections in the beam's along-/cross-track frame
(AT + along travel, XT + left), as in refit_pass.py; error = -correction.
FABDEM heights are EGM2008, so photons use h_ph - geoid; a free vertical offset
is fitted (fit_dz) for FABDEM and dtm30. If FABDEM is displaced by s relative to
the ALS frame, then corr_FABDEM = corr_ALS + s, and control measures s.

Outputs in <work_dir>/fabdem/: pick.csv, photons/, matched_passes.parquet,
matched_beams.parquet, control.parquet, sweep.parquet.

Usage:
    uv run python fabdem_offsets.py pick --config CFG
    uv run python fabdem_offsets.py all --config CFG [--jobs 10]
"""
import argparse
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.interpolate import RegularGridInterpolator

import refit_pass as RP
from phoreal.als.swath import create_sampled_grids, dtm_path_for
from phoreal.config import load_config
from phoreal.geo.fabdem import BlockMeanSampler, FabdemSampler, orthometric
from phoreal.geolocation import make_cost_function
from phoreal.io import processing
from phoreal.io.readers import read_photon_dataframe


# --------------------------------------------------------------------------- #
# Setup
# --------------------------------------------------------------------------- #

def setup(cfg):
    work = Path(cfg['work_dir'])
    fab = dict(grid_at_step_m=10.0, grid_xt_step_m=1.0, search_m=10.0, max_photons_matched=20000, max_photons_sweep=20000,
               sweep_km=[2, 5, 10, 20, 50, 100, 200, 'all'], n_granules=10, block_m=30.0,
               patch_m=5000.0, patch_step_m=10.0, patch_max_points=50000,
               max_photons_full=100000, steep_deg=10.0, open_canopy_frac=0.05)
    fab.update(cfg.get('fabdem', {}))
    RP.SEARCH = float(fab['search_m'])
    out = work / 'fabdem'
    (out / 'photons').mkdir(parents=True, exist_ok=True)
    (out / 'parts').mkdir(parents=True, exist_ok=True)
    tiles = gpd.read_file(work / 'als_inventory' / 'als_tiles.gpkg')
    zones = tiles['utm_epsg'].dropna().astype(int).unique()
    if len(zones) != 1:
        raise SystemExit(f'ALS tiles span several UTM zones {zones}')
    utm = f'EPSG:{zones[0]}'
    tiles = tiles[['file_name', 'geometry']].to_crs(utm)
    tiles['path'] = [dtm_path_for(f, cfg['als']['dtm_dir']) for f in tiles['file_name']]
    gran = Path(cfg['granule_dir'])
    return dict(work=work, out=out, fab=fab, off=cfg['offsets'], utm=utm, tiles=tiles,
                atl03=gran / cfg.get('atl03_subdir', 'ATL03_subset'),
                atl03_full=gran / cfg.get('atl03_full_subdir', 'atl03/full'),
                atl08=gran / cfg.get('atl08_subdir', 'ATL08'),
                refit=work / 'offsets' / 'refit_cache', pass_dir=work / 'offsets' / 'pass_refit')


# --------------------------------------------------------------------------- #
# pick
# --------------------------------------------------------------------------- #

def pick(S):
    W = S['work'] / 'offsets'
    p = pd.read_parquet(S['pass_dir'] / 'passes.parquet')
    o = pd.read_parquet(W / 'offsets.parquet', columns=['granule_03', 'granule_08', 'window_kind', 'status',
                                                         'lat_center', 'terrain_slope_deg'])
    o = o[(o.window_kind == 'segment') & (o.status == 'done')]
    g = o.groupby('granule_03').agg(granule_08=('granule_08', 'first'), lat_min=('lat_center', 'min'),
                                    lat_max=('lat_center', 'max'), slope_med=('terrain_slope_deg', 'median'),
                                    slope_p90=('terrain_slope_deg', lambda x: np.nanpercentile(x, 90)))
    q = p[p.n_beams >= 4].groupby('granule_03').agg(key=('key', 'first'), n_pass4=('pass_id', 'size'),
                                                    orient=('sc_orient', 'first'),
                                                    heading=('heading_deg', 'median'))
    g = g.join(q, how='inner')
    h = g.heading % 360
    g['dir'] = np.where((h < 90) | (h > 270), 'asc', 'desc')
    rng = np.random.default_rng(0)
    chosen = []

    def take(df, stratum):
        df = df[~df.index.isin([c[0] for c in chosen])]
        if len(df):
            chosen.append((df.index[0], stratum))

    combos = [('forward', 'asc'), ('forward', 'desc'), ('backward', 'asc'), ('backward', 'desc')]
    for o_, d_ in combos:       # uplands: reach the southern mountains, most relief first
        c = g[(g.orient == o_) & (g.dir == d_) & (g.lat_min < 49.7) & (g.n_pass4 >= 6)]
        take(c.sort_values('slope_p90', ascending=False), 'upland')
    for o_, d_ in combos:       # typical: random among well-covered passes
        c = g[(g.orient == o_) & (g.dir == d_) & (g.n_pass4 >= 8)]
        take(c.sample(frac=1, random_state=int(rng.integers(1e9))), 'typical')
    for o_ in ['forward', 'backward']:   # lowland only (negative control)
        c = g[(g.orient == o_) & (g.lat_min > 51.5) & (g.n_pass4 >= 4)]
        take(c.sample(frac=1, random_state=int(rng.integers(1e9))), 'lowland')
    sel = g.loc[[c[0] for c in chosen]].assign(stratum=[c[1] for c in chosen])
    sel = sel.head(int(S['fab']['n_granules'])).reset_index()
    sel.to_csv(S['out'] / 'pick.csv', index=False)
    print(sel[['granule_03', 'stratum', 'orient', 'dir', 'lat_min', 'lat_max', 'slope_med', 'slope_p90',
               'n_pass4']].round(2).to_string(index=False))
    return sel


# --------------------------------------------------------------------------- #
# Photons
# --------------------------------------------------------------------------- #

def photons(S, row):
    """Ground photons of all beams that ran in the ALS refit, with geoid and on_als flag."""
    stem = Path(row['granule_03']).stem
    f = S['out'] / 'photons' / f'{stem}.parquet'
    if f.exists():
        return pd.read_parquet(f)
    a03, a08 = S['atl03'] / row['granule_03'], S['atl08'] / row['granule_08']
    parts = []
    for c in sorted(S['refit'].glob(f'{stem}_gt*.parquet')):
        gt = c.stem.split('_')[-1]
        ph = read_photon_dataframe(str(a03), gt, atl08_file=str(a08))
        geoid = processing.get_atl03_segment_to_photon(str(a03), gt, '/geophys_corr/geoid')
        ph['geoid'] = np.asarray(geoid, float)
        ph = ph[(ph['atl08_class'] == 1) & (ph['quality_ph'] == 0)]
        als_t = pd.read_parquet(c, columns=['delta_time'])['delta_time'].to_numpy()
        ph = ph[['longitude', 'latitude', 'alongtrack', 'h_ph', 'delta_time', 'geoid']].copy()
        ph['on_als'] = np.isin(ph['delta_time'].to_numpy(), als_t)
        ph['h_orth'] = orthometric(ph['h_ph'], ph['geoid'])
        ph['gt'] = gt
        parts.append(ph.sort_values('delta_time', kind='stable'))
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    df.to_parquet(f)
    return df


def beams_of(ph):
    return {gt: d.reset_index(drop=True) for gt, d in ph.groupby('gt')}


# --------------------------------------------------------------------------- #
# Fitting helpers
# --------------------------------------------------------------------------- #

def window_cost(d, interp, zcol, off, cap, seed=0):
    """Cost function on photons d (one beam), capped like refit_pass.BeamCache."""
    if len(d) < off['min_window_photons']:
        return None, len(d)
    if cap and len(d) > cap:
        d = d.iloc[np.sort(np.random.default_rng(seed).choice(len(d), cap, replace=False))]
    f = make_cost_function(d['alongtrack'], np.zeros(len(d)), d[zcol], interp,
                           fit_dz=True, min_valid_frac=off['min_valid_frac'])
    return f, len(d)


def joint_and_solo(costs, weights, gts, jackknife=True):
    zero = [(0.0, 0.0)] * len(costs)
    if jackknife:
        j = RP.solve(costs, weights, zero)
    else:
        at, xt, jm, J = RP.fit(costs, weights, zero)
        j = dict(corr_at=at, corr_xt=xt, cost_opt=jm, cost_zero=J((0.0, 0.0)),
                 boundary_hit=bool(np.isfinite(at) and max(abs(at), abs(xt)) > RP.SEARCH - 0.5))
    solo = []
    for f, n, gt in zip(costs, weights, gts):
        a, x, jm, J = RP.fit([f], [n], [(0.0, 0.0)])
        solo.append(dict(gt=gt, n_photons=n, corr_at=a, corr_xt=x, cost_opt=jm, cost_zero=J((0.0, 0.0)),
                         boundary=bool(np.isfinite(a) and max(abs(a), abs(x)) > RP.SEARCH - 0.5)))
    return j, solo


def grids_for(S, beams, surface):
    fab = S['fab']
    xt_lim = RP.SEARCH + 5.0
    if surface == 'fabdem':
        sampler = FabdemSampler(S['fab']['tile_dir'], crs=S['utm'])
    else:
        sampler = BlockMeanSampler(S['tiles'], block=fab['block_m'])
    return create_sampled_grids(beams, S['utm'], sampler,
                                resolution=(fab['grid_at_step_m'], fab['grid_xt_step_m']),
                                crosstrack_limit=xt_lim, at_pad=xt_lim)


# --------------------------------------------------------------------------- #
# Stage 1: matched passes
# --------------------------------------------------------------------------- #

def matched(S, row, ph):
    passes = pd.read_parquet(S['pass_dir'] / 'passes.parquet')
    passes = passes[passes.granule_03 == row['granule_03']]
    beams = beams_of(ph)
    als_beams = {gt: d[d.on_als].reset_index(drop=True) for gt, d in beams.items()}
    als_beams = {gt: d for gt, d in als_beams.items() if len(d)}
    P, B = [], []
    for surface, zcol, grid_beams in [('fabdem', 'h_orth', beams), ('dtm30', 'h_ph', als_beams)]:
        grids = grids_for(S, grid_beams, surface)
        for _, p in passes.iterrows():
            costs, weights, gts = [], [], []
            for gt, d in als_beams.items():
                if gt not in grids:
                    continue
                t = d['delta_time'].to_numpy()
                lo, hi = np.searchsorted(t, [p.t0, p.t1])
                f, n = window_cost(d.iloc[lo:hi], grids[gt], zcol, S['off'],
                                   S['fab']['max_photons_matched'])
                if f is not None:
                    costs.append(f); weights.append(n); gts.append(gt)
            if not costs:
                continue
            j, solo = joint_and_solo(costs, weights, gts, jackknife=True)
            P.append(dict(pass_id=p.pass_id, granule_03=row['granule_03'], surface=surface,
                          n_beams_fit=len(costs), **{f'm1_{k}': v for k, v in j.items()}))
            B += [dict(pass_id=p.pass_id, surface=surface, **s) for s in solo]
    return pd.DataFrame(P), pd.DataFrame(B)


# --------------------------------------------------------------------------- #
# Stage 0: FABDEM vs DTM patches
# --------------------------------------------------------------------------- #

def control(S, row, ph):
    fab = S['fab']
    passes = pd.read_parquet(S['pass_dir'] / 'passes.parquet')
    passes = passes[(passes.granule_03 == row['granule_03']) & (passes.n_beams >= 4)]
    to_utm = Transformer.from_crs('EPSG:4326', S['utm'], always_xy=True)
    centre = ph[ph.on_als & ph['gt'].isin(['gt2l', 'gt2r'])]
    if centre.empty:
        centre = ph[ph.on_als]
    t = centre['delta_time'].to_numpy()
    fine = BlockMeanSampler(S['tiles'])          # for .fine (1 m DTM)
    fsamp = FabdemSampler(fab['tile_dir'], crs=S['utm'])
    half, step = fab['patch_m'] / 2, fab['patch_step_m']
    rows = []
    for _, p in passes.iterrows():
        k = np.searchsorted(t, 0.5 * (p.t0 + p.t1))
        if k >= len(t):
            continue
        c = centre.iloc[k]
        cx, cy = to_utm.transform(c['longitude'], c['latitude'])
        g = np.arange(-half + step / 2, half, step)
        X, Y = [v.ravel() for v in np.meshgrid(cx + g, cy + g)]
        z = fine.fine(X, Y)
        ok = np.isfinite(z)
        if ok.sum() < 1000:
            continue
        X, Y, z = X[ok], Y[ok], z[ok]
        if len(X) > fab['patch_max_points']:
            s = np.sort(np.random.default_rng(0).choice(len(X), fab['patch_max_points'], replace=False))
            X, Y, z = X[s], Y[s], z[s]
        # patch points are spread in x and y, so a 5 m grid does not snap the optimum
        pad = RP.SEARCH + 15.0
        gx = np.arange(cx - half - pad, cx + half + pad + 1e-6, 5.0)
        gy = np.arange(cy - half - pad, cy + half + pad + 1e-6, 5.0)
        GX, GY = np.meshgrid(gx, gy, indexing='ij')
        F = fsamp(GX.ravel(), GY.ravel()).reshape(GX.shape)
        interp = RegularGridInterpolator((gx, gy), F, bounds_error=False, fill_value=np.nan)
        cost = make_cost_function(X, Y, z, interp, fit_dz=True, min_valid_frac=S['off']['min_valid_frac'])
        sx, sy, jm, J = RP.fit([cost], [1], [(0.0, 0.0)])
        dz = np.nan
        if np.isfinite(sx):
            fz = interp((X + sx, Y + sy))
            dz = float(np.nanmedian(z - fz))
        rows.append(dict(pass_id=p.pass_id, granule_03=row['granule_03'], x=cx, y=cy,
                         lon=c['longitude'], lat=c['latitude'], shift_x=sx, shift_y=sy,
                         cost_opt=jm, cost_zero=J((0.0, 0.0)), dz_dtm_minus_fabdem=dz,
                         relief_m=float(np.percentile(z, 95) - np.percentile(z, 5)),
                         boundary=bool(np.isfinite(sx) and max(abs(sx), abs(sy)) > RP.SEARCH - 0.5),
                         n_points=len(X)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Stage 2: window-length sweep
# --------------------------------------------------------------------------- #

def sweep(S, row, ph):
    passes = pd.read_parquet(S['pass_dir'] / 'passes.parquet')
    passes = passes[passes.granule_03 == row['granule_03']]
    pc = 0.5 * (passes.t0 + passes.t1).to_numpy()
    beams = beams_of(ph)
    grids = grids_for(S, beams, 'fabdem')
    t_all = ph['delta_time'].to_numpy()
    T0, T1 = t_all.min(), t_all.max()
    rows = []
    for L in S['fab']['sweep_km']:
        if L == 'all':
            edges = np.array([T0, T1 + 1e-6])
        else:
            dt = float(L) * 1000 / RP.GROUND_SPEED
            n = max(1, int(np.ceil((T1 - T0) / dt)))
            edges = T0 + np.arange(n + 1) * dt
        for w0, w1 in zip(edges[:-1], edges[1:]):
            inside = (pc >= w0) & (pc < w1)
            if not inside.any():
                continue          # no ALS reference in this window
            costs, weights, gts = [], [], []
            for gt, d in beams.items():
                if gt not in grids:
                    continue
                t = d['delta_time'].to_numpy()
                lo, hi = np.searchsorted(t, [w0, w1])
                f, nph = window_cost(d.iloc[lo:hi], grids[gt], 'h_orth', S['off'],
                                     S['fab']['max_photons_sweep'])
                if f is not None:
                    costs.append(f); weights.append(nph); gts.append(gt)
            if not costs:
                continue
            j, solo = joint_and_solo(costs, weights, gts, jackknife=False)
            span_km = (min(w1, T1) - max(w0, T0)) * RP.GROUND_SPEED / 1000
            base = dict(granule_03=row['granule_03'], L=str(L), t0=w0, t1=w1, span_km=span_km,
                        pass_ids=','.join(passes.pass_id.to_numpy()[inside]))
            rows.append(dict(base, fit='joint', gt='all', n_beams_fit=len(costs),
                             n_photons=int(sum(weights)), **j))
            for s in solo:
                rows.append(dict(base, fit='solo', n_beams_fit=1,
                                 **{k: v for k, v in s.items() if k != 'boundary'}, boundary_hit=s['boundary']))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Stage 3: full granules
# --------------------------------------------------------------------------- #

def full_name(row):
    return row['granule_08'].replace('ATL08_', 'ATL03_')


def download_full(S, rows):
    """Whole ATL03 granules (no subsetting) for the picked granules."""
    import earthaccess
    g = pd.read_parquet(S['work'] / 'granules' / 'granules.parquet')
    url = dict(zip(g['name_08'], g['url_03']))
    S['atl03_full'].mkdir(parents=True, exist_ok=True)
    todo = [url[r['granule_08']] for r in rows if not (S['atl03_full'] / full_name(r)).exists()]
    print(f'{len(todo)} full ATL03 granules to download', flush=True)
    if todo:
        earthaccess.login(strategy='netrc')
        earthaccess.download(todo, local_path=str(S['atl03_full']), threads=4, show_progress=False)


def _seg_to_ph(f, gt, field):
    """ATL03 segment-rate field expanded to photon rate (vectorised)."""
    cnt = f[f'{gt}/geolocation/segment_ph_cnt'][:].astype(np.int64)
    beg = f[f'{gt}/geolocation/ph_index_beg'][:].astype(np.int64)
    v = f[f'{gt}/{field}'][:]
    n = len(f[f'{gt}/heights/h_ph'])
    out = np.full(n, np.nan)
    ok = (beg > 0) & (cnt > 0)
    idx = np.repeat(beg[ok] - 1, cnt[ok]) + (np.arange(cnt[ok].sum()) - np.repeat(np.cumsum(cnt[ok]) - cnt[ok], cnt[ok]))
    out[idx] = np.repeat(v[ok].astype(float), cnt[ok])
    return out


def photons_full(S, row):
    """
    Ground photons (ATL08 class 1, quality 0) of the whole granule, for the beams
    that ran in the ALS refit, plus the 100 m along-track canopy fraction
    (ATL08 canopy / (ground + canopy) photons) for the open-ground filter.
    """
    import h5py
    stem = Path(row['granule_03']).stem
    f_out = S['out'] / 'photons_full' / f'{stem}.parquet'
    if f_out.exists():
        return pd.read_parquet(f_out)
    f_out.parent.mkdir(exist_ok=True)
    a03, a08 = S['atl03_full'] / full_name(row), S['atl08'] / row['granule_08']
    gts = [c.stem.split('_')[-1] for c in sorted(S['refit'].glob(f'{stem}_gt*.parquet'))]
    parts = []
    for gt in gts:
        cls = processing.get_atl08_class_to_atl03(str(a03), str(a08), gt)
        with h5py.File(a03, 'r') as f:
            q = f[f'{gt}/heights/quality_ph'][:]
            cls = np.asarray(cls[:len(q)])
            at = _seg_to_ph(f, gt, 'geolocation/segment_dist_x') + f[f'{gt}/heights/dist_ph_along'][:]
            # canopy fraction per 100 m along-track bin, from all classified photons
            b = np.floor(at / 100.0).astype(np.int64)
            veg = (cls == 2) | (cls == 3)
            sig = veg | (cls == 1)
            ub, inv = np.unique(b, return_inverse=True)
            n_sig = np.bincount(inv, weights=sig, minlength=len(ub))
            n_veg = np.bincount(inv, weights=veg, minlength=len(ub))
            with np.errstate(invalid='ignore', divide='ignore'):
                cf = (n_veg / n_sig)[inv]
            keep = (cls == 1) & (q == 0)
            geoid = _seg_to_ph(f, gt, 'geophys_corr/geoid')
            ph = pd.DataFrame(dict(longitude=f[f'{gt}/heights/lon_ph'][:][keep],
                                   latitude=f[f'{gt}/heights/lat_ph'][:][keep],
                                   alongtrack=at[keep], h_ph=f[f'{gt}/heights/h_ph'][:][keep].astype(float),
                                   delta_time=f[f'{gt}/heights/delta_time'][:][keep], geoid=geoid[keep],
                                   canopy_frac=cf[keep].astype(np.float32)))
        ph = ph[np.isfinite(ph.geoid) & (np.abs(ph.geoid) < 200)]
        ph['h_orth'] = orthometric(ph['h_ph'], ph['geoid'])
        ph['gt'] = gt
        parts.append(ph.sort_values('delta_time', kind='stable'))
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    df.to_parquet(f_out)
    return df


def utm_for(lon, lat):
    zone = int(np.floor((np.nanmedian(lon) + 180) / 6)) + 1
    return f"EPSG:{(32600 if np.nanmedian(lat) >= 0 else 32700) + zone}"


def grid_slope_deg(interp, at, h=15.0):
    """FABDEM slope at the photons from the at/xt grid (30 m baselines)."""
    z = lambda a, x: interp(np.column_stack([a, np.full(len(a), x)]))
    gat = (z(at + h, 0.0) - z(at - h, 0.0)) / (2 * h)
    gxt = (z(at, h) - z(at, -h)) / (2 * h)
    return np.degrees(np.arctan(np.hypot(gat, gxt)))


def fullgranule(S, row, ph_pl):
    """
    Whole-granule FABDEM fits, unfiltered and on steep open ground only
    (FABDEM slope >= steep_deg and canopy fraction < open_canopy_frac):
    windows = the Poland part (same time range as the stage 2 'all' window),
    granule thirds, and the full granule; joint and per-beam fits.
    """
    fab = S['fab']
    ph = photons_full(S, row)
    if ph.empty:
        return pd.DataFrame()
    utm = utm_for(ph.longitude, ph.latitude)
    beams = beams_of(ph)
    xt_lim = RP.SEARCH + 5.0
    grids = create_sampled_grids(beams, utm, FabdemSampler(fab['tile_dir'], crs=utm),
                                 resolution=(fab['grid_at_step_m'], fab['grid_xt_step_m']),
                                 crosstrack_limit=xt_lim, at_pad=xt_lim)
    for gt, d in beams.items():
        if gt in grids:
            d['slope'] = grid_slope_deg(grids[gt], d['alongtrack'].to_numpy())
            d['on_fab'] = np.isfinite(grids[gt](np.column_stack([d['alongtrack'], np.zeros(len(d))])))
        else:
            d['slope'], d['on_fab'] = np.nan, False
    t_all = ph['delta_time'].to_numpy()
    T0, T1 = t_all.min(), t_all.max()
    third = (T1 - T0) / 3
    windows = [('poland', ph_pl['delta_time'].min(), ph_pl['delta_time'].max() + 1e-6)]
    windows += [(f'third{i + 1}', T0 + i * third, T0 + (i + 1) * third + (1e-6 if i == 2 else 0)) for i in range(3)]
    windows += [('full', T0, T1 + 1e-6)]
    passes = pd.read_parquet(S['pass_dir'] / 'passes.parquet')
    passes = passes[passes.granule_03 == row['granule_03']]
    pc = 0.5 * (passes.t0 + passes.t1).to_numpy()
    rows = []
    for filt in ['none', 'steep_open']:
        for name, w0, w1 in windows:
            costs, weights, gts, info = [], [], [], []
            for gt, d in beams.items():
                if gt not in grids:
                    continue
                t = d['delta_time'].to_numpy()
                lo, hi = np.searchsorted(t, [w0, w1])
                dd = d.iloc[lo:hi]
                n_land = int(dd.on_fab.sum())
                if filt == 'steep_open':
                    dd = dd[(dd.slope >= fab['steep_deg']) & (dd.canopy_frac < fab['open_canopy_frac'])]
                info.append((gt, len(dd), n_land, float(np.nanmedian(d.iloc[lo:hi].slope)) if hi > lo else np.nan))
                f, nph = window_cost(dd, grids[gt], 'h_orth', S['off'], fab['max_photons_full'])
                if f is not None:
                    costs.append(f); weights.append(nph); gts.append(gt)
            n_sel = sum(i[1] for i in info)
            base = dict(granule_03=row['granule_03'], utm=utm, filter=filt, window=name, t0=w0, t1=w1,
                        span_km=(min(w1, T1) - max(w0, T0)) * RP.GROUND_SPEED / 1000,
                        n_photons_land=sum(i[2] for i in info), n_photons_sel=n_sel,
                        slope_med=float(np.nanmedian([i[3] for i in info])) if info else np.nan,
                        pass_ids=','.join(passes.pass_id.to_numpy()[(pc >= w0) & (pc < w1)]))
            if not costs:
                rows.append(dict(base, fit='joint', gt='all', n_beams_fit=0))
                continue
            j, solo = joint_and_solo(costs, weights, gts, jackknife=False)
            rows.append(dict(base, fit='joint', gt='all', n_beams_fit=len(costs), n_photons=int(sum(weights)), **j))
            for s in solo:
                rows.append(dict(base, fit='solo', n_beams_fit=1,
                                 **{k: v for k, v in s.items() if k != 'boundary'}, boundary_hit=s['boundary']))
    # photon-level filter summary for the report
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Review
# --------------------------------------------------------------------------- #

def _rs(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def _stats(d_at, d_xt, extra=None):
    d_at, d_xt = np.asarray(d_at, float), np.asarray(d_xt, float)
    ok = np.isfinite(d_at) & np.isfinite(d_xt)
    a, x = d_at[ok], d_xt[ok]
    r = dict(n=int(ok.sum()), med_at=np.median(a) if len(a) else np.nan, med_xt=np.median(x) if len(x) else np.nan,
             rsd_at=_rs(a), rsd_xt=_rs(x),
             rmse_at=np.sqrt(np.mean(a ** 2)) if len(a) else np.nan,
             rmse_xt=np.sqrt(np.mean(x ** 2)) if len(x) else np.nan,
             within1m=float(np.mean(np.hypot(a, x) <= 1.0)) if len(a) else np.nan,
             within2m=float(np.mean(np.hypot(a, x) <= 2.0)) if len(a) else np.nan)
    r.update(extra or {})
    return r


def pass_track_dir(S):
    """Unit along-track direction (UTM) per pass, from its photons (for stage-0 rotation)."""
    to_utm = Transformer.from_crs('EPSG:4326', S['utm'], always_xy=True)
    passes = pd.read_parquet(S['pass_dir'] / 'passes.parquet')
    out = {}
    for f in sorted((S['out'] / 'photons').glob('*.parquet')):
        ph = pd.read_parquet(f, columns=['longitude', 'latitude', 'delta_time', 'gt'])
        g = passes[passes.granule_03.str.startswith(f.stem)]
        for _, p in g.iterrows():
            d = ph[(ph.delta_time >= p.t0) & (ph.delta_time <= p.t1)]
            if len(d) < 2:
                continue
            d = d[d['gt'] == d['gt'].mode().iloc[0]].sort_values('delta_time')
            x, y = to_utm.transform(d.longitude.to_numpy()[[0, -1]], d.latitude.to_numpy()[[0, -1]])
            v = np.array([x[1] - x[0], y[1] - y[0]]); n = np.hypot(*v)
            if n > 0:
                out[p.pass_id] = v / n
    return out


def stage0_fn(S, c=None, tdir=None):
    """f(pass_id) -> stage-0 FABDEM shift in that pass's at/xt frame (own patch if usable, else the median)."""
    c = pd.read_parquet(S['out'] / 'control.parquet') if c is None else c
    tdir = pass_track_dir(S) if tdir is None else tdir
    cok = c[~c.boundary & c.shift_x.notna()]
    s_glob = np.array([cok.shift_x.median(), cok.shift_y.median()])
    ctl = c.set_index('pass_id')

    def f(pid):
        v = tdir.get(pid)
        if v is None:
            return np.nan, np.nan
        s = s_glob
        if pid in ctl.index and not ctl.loc[pid, 'boundary'] and np.isfinite(ctl.loc[pid, 'shift_x']):
            s = np.array([ctl.loc[pid, 'shift_x'], ctl.loc[pid, 'shift_y']])
        n = np.array([-v[1], v[0]])
        return float(s @ v), float(s @ n)
    return f


def review(S):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    O, R = S['out'], S['out'] / 'review'
    R.mkdir(exist_ok=True)
    passes = pd.read_parquet(S['pass_dir'] / 'passes.parquet').set_index('pass_id')
    als_beams = pd.read_parquet(S['pass_dir'] / 'beams.parquet').set_index(['pass_id', 'gt'])
    pick_ = pd.read_csv(O / 'pick.csv').set_index('granule_03')
    tdir = pass_track_dir(S)
    lines = []

    # ---- stage 0: FABDEM vs DTM
    c = pd.read_parquet(O / 'control.parquet')
    cok = c[~c.boundary & c.shift_x.notna()]
    s0 = dict(n=len(c), n_ok=len(cok), boundary_frac=float(c.boundary.mean()),
              med_x=cok.shift_x.median(), med_y=cok.shift_y.median(),
              rsd_x=_rs(cok.shift_x), rsd_y=_rs(cok.shift_y), med_dz=cok.dz_dtm_minus_fabdem.median(),
              med_relief=cok.relief_m.median())
    s0_rel = {k: dict(med_x=v.shift_x.median(), med_y=v.shift_y.median(), n=len(v))
              for k, v in cok.groupby(pd.cut(cok.relief_m, [0, 10, 30, 100, 1e4]), observed=True)}
    lines.append('STAGE 0  FABDEM shift vs 1 m DTM on 5x5 km patches (UTM x=E-ish, y=N-ish; FABDEM = DTM + s)')
    lines.append(pd.Series(s0).round(2).to_string())
    lines.append('by patch relief (P95-P5, m):\n' + pd.DataFrame(s0_rel).T.round(2).to_string())
    stage0_atxt = stage0_fn(S, c, tdir)

    # ---- stage 1: matched passes
    m = pd.read_parquet(O / 'matched_passes.parquet')
    m = m.join(passes[['m1_corr_at', 'm1_corr_xt', 'm1_boundary_hit', 'n_beams', 'granule_03']].add_prefix('als_'),
               on='pass_id')
    m = m[~m.als_m1_boundary_hit & m.als_m1_corr_at.notna()]
    m['stratum'] = m.granule_03.map(pick_.stratum)
    s0v = np.array([stage0_atxt(p) for p in m.pass_id])
    m['s0_at'], m['s0_xt'] = s0v[:, 0], s0v[:, 1]
    rows = []
    for (surf, strat), g in list(m.groupby(['surface', 'stratum'])) + [((k, 'all'), g) for k, g in m.groupby('surface')]:
        ok = ~g.m1_boundary_hit
        base = dict(surface=surf, stratum=strat, passes=len(g), boundary_frac=float(g.m1_boundary_hit.mean()))
        rows.append(_stats(g.m1_corr_at[ok] - g.als_m1_corr_at[ok], g.m1_corr_xt[ok] - g.als_m1_corr_xt[ok],
                           dict(base, corrected=False)))
        if surf == 'fabdem':
            rows.append(_stats(g.m1_corr_at[ok] - g.s0_at[ok] - g.als_m1_corr_at[ok],
                               g.m1_corr_xt[ok] - g.s0_xt[ok] - g.als_m1_corr_xt[ok], dict(base, corrected=True)))
    t1 = pd.DataFrame(rows)
    t1.to_csv(R / 'stage1_matched.csv', index=False)
    lines.append('\nSTAGE 1  joint fit on the ALS-refit passes (<= 20 km, same photons); diff = surface - ALS (m)')
    lines.append(t1.round(2).to_string(index=False))

    # ---- stage 2: sweep
    w = pd.read_parquet(O / 'sweep.parquet')
    w['stratum'] = w.granule_03.map(pick_.stratum)
    order = [str(v) for v in S['fab']['sweep_km']]
    loc, avg = [], []
    for _, r in w.iterrows():
        pids = [p for p in r.pass_ids.split(',') if p in passes.index and not passes.loc[p, 'm1_boundary_hit']]
        if not pids:
            continue
        if r.fit == 'joint':
            ref = passes.loc[pids, ['m1_corr_at', 'm1_corr_xt', 'n_photons']]
        else:
            idx = [(p, r['gt']) for p in pids if (p, r['gt']) in als_beams.index]
            if not idx:
                continue
            ref = als_beams.loc[idx]
            ref = ref[~ref.solo_boundary].drop(columns=['m1_corr_at', 'm1_corr_xt']).rename(
                columns={'solo_corr_at': 'm1_corr_at', 'solo_corr_xt': 'm1_corr_xt'})
            if ref.empty:
                continue
        s0 = np.nanmedian(np.array([stage0_atxt(p) for p in pids]), axis=0)
        common = dict(L=r.L, fit=r.fit, stratum=r.stratum, boundary=r.boundary_hit, span_km=r.span_km)
        for _, q in ref.iterrows():
            loc.append(dict(common, d_at=r.corr_at - q.m1_corr_at, d_xt=r.corr_xt - q.m1_corr_xt,
                            dc_at=r.corr_at - s0[0] - q.m1_corr_at, dc_xt=r.corr_xt - s0[1] - q.m1_corr_xt,
                            z_at=-q.m1_corr_at, z_xt=-q.m1_corr_xt))
        wt = ref['n_photons'].to_numpy(float)
        ma, mx = np.average(ref.m1_corr_at, weights=wt), np.average(ref.m1_corr_xt, weights=wt)
        avg.append(dict(common, d_at=r.corr_at - ma, d_xt=r.corr_xt - mx,
                        dc_at=r.corr_at - s0[0] - ma, dc_xt=r.corr_xt - s0[1] - mx, n_ref=len(ref),
                        z_at=-ma, z_xt=-mx))
    tabs = []
    for name, d in [('local', pd.DataFrame(loc)), ('average', pd.DataFrame(avg))]:
        for (fit_, L), g in d.groupby(['fit', 'L']):
            ok = ~g.boundary.astype(bool)
            base = dict(score=name, fit=fit_, L=L, windows=len(g), boundary_frac=float(g.boundary.mean()),
                        span_km=g.span_km.median())
            tabs.append(_stats(g.d_at[ok], g.d_xt[ok], dict(base, corrected=False)))
            tabs.append(_stats(g.dc_at[ok], g.dc_xt[ok], dict(base, corrected=True)))
            tabs.append(_stats(g.z_at[ok], g.z_xt[ok], dict(base, corrected='no correction')))
    t2 = pd.DataFrame(tabs)
    t2['corrected'] = t2.corrected.astype(str)
    t2['L'] = pd.Categorical(t2.L, order, ordered=True)
    t2 = t2.sort_values(['score', 'fit', 'corrected', 'L'])
    t2.to_csv(R / 'stage2_sweep.csv', index=False)
    lines.append('\nSTAGE 2  FABDEM window-length sweep; diff = FABDEM - ALS reference (m)')
    lines.append(t2[(t2.fit == 'joint') & (t2.corrected != 'no correction')].round(2).to_string(index=False))
    (R / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    # ---- figure: RMSE vs window length (joint fits)
    from pilot_review import INK, INK2, style
    style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    xs = np.arange(len(order))
    cols = {'local': '#2a78d6', 'average': '#eb6834'}
    for ax, comp in zip(axes, ['at', 'xt']):
        for score in ['local', 'average']:
            for corr, ls, mk in [(False, '-', 'o'), (True, '--', 's')]:
                g = t2[(t2.fit == 'joint') & (t2.score == score) & (t2.corrected == str(corr))].set_index('L')
                g = g.reindex(order)
                ax.plot(xs, g[f'rmse_{comp}'], ls, color=cols[score], marker=mk, ms=5, lw=2,
                        mfc=cols[score] if not corr else 'white',
                        label=f"vs ALS {'at window centre' if score == 'local' else 'window average'}"
                              f"{', FABDEM shift removed' if corr else ''}")
        for surf, ls_ in [('dtm30', ':')]:
            r1 = t1[(t1.surface == surf) & (t1.stratum == 'all')]
            if len(r1):
                ax.axhline(r1[f'rmse_{comp}'].iloc[0], color=INK2, ls=ls_, lw=1.2,
                           label='1 m DTM averaged to 30 m, 20 km passes')
        ax.set_xticks(xs, [f'{v} km' if v != 'all' else 'all of\nPoland' for v in order])
        ax.set_title({'at': 'Along-track', 'xt': 'Cross-track'}[comp], loc='left', color=INK)
        ax.set_xlabel('FABDEM window length (joint fit, all beams)')
    axes[0].set_ylabel('RMSE of FABDEM shift - ALS shift (m)\n(boundary hits excluded)')
    axes[0].legend(fontsize=7.5, loc='upper right')
    fig.suptitle('Does a longer FABDEM window recover the ALS geolocation shift?', x=0.01, ha='left', color=INK)
    fig.tight_layout(); fig.savefig(R / 'fig_rmse_vs_window.png', dpi=150); plt.close(fig)

    # ---- figure: stage 1 scatter
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, comp in zip(axes, ['at', 'xt']):
        for surf, col in [('dtm30', '#52514e'), ('fabdem', '#2a78d6')]:
            g = m[(m.surface == surf) & ~m.m1_boundary_hit]
            ax.scatter(g[f'als_m1_corr_{comp}'], g[f'm1_corr_{comp}'], s=14, color=col, alpha=0.7,
                       label={'dtm30': 'DTM averaged to 30 m', 'fabdem': 'FABDEM'}[surf])
        ax.plot([-10, 10], [-10, 10], color=INK2, lw=0.8)
        ax.set_xlim(-10, 10); ax.set_ylim(-10, 10); ax.set_aspect('equal')
        ax.set_xlabel(f'ALS 1 m DTM shift (m)'); ax.set_ylabel('coarse-surface shift (m)')
        ax.set_title({'at': 'Along-track', 'xt': 'Cross-track'}[comp], loc='left', color=INK)
    axes[0].legend(fontsize=8)
    fig.suptitle('Same 20 km passes and photons: coarse surface vs ALS (joint fit)', x=0.01, ha='left', color=INK)
    fig.tight_layout(); fig.savefig(R / 'fig_stage1_scatter.png', dpi=150); plt.close(fig)


def review_full(S):
    """Stage 3: every window is scored against the granule's ALS passes in Poland."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pilot_review import INK, INK2, style
    O, R = S['out'], S['out'] / 'review'
    R.mkdir(exist_ok=True)
    passes = pd.read_parquet(S['pass_dir'] / 'passes.parquet')
    passes = passes[~passes.m1_boundary_hit & passes.m1_corr_at.notna()]
    als_beams = pd.read_parquet(S['pass_dir'] / 'beams.parquet')
    als_beams = als_beams[~als_beams.solo_boundary & als_beams.solo_corr_at.notna()]
    pick_ = pd.read_csv(O / 'pick.csv').set_index('granule_03')
    s0f = stage0_fn(S)
    w = pd.read_parquet(O / 'fullgranule.parquet')
    w['stratum'] = w.granule_03.map(pick_.stratum)
    w['wkind'] = np.where(w.window.str.startswith('third'),
                          np.where(w.pass_ids.fillna('').str.len() > 0, 'third_with_poland', 'third_no_poland'),
                          w.window)
    loc, avg = [], []
    for _, r in w.iterrows():
        gp = passes[passes.granule_03 == r.granule_03]
        if r.fit == 'joint':
            ref = gp[['pass_id', 'm1_corr_at', 'm1_corr_xt', 'n_photons']]
        else:
            ref = als_beams[als_beams.pass_id.isin(gp.pass_id) & (als_beams['gt'] == r['gt'])]
            ref = ref.drop(columns=['m1_corr_at', 'm1_corr_xt']).rename(
                columns={'solo_corr_at': 'm1_corr_at', 'solo_corr_xt': 'm1_corr_xt'})
        if ref.empty:
            continue
        s0 = np.nanmedian(np.array([s0f(p) for p in gp.pass_id]), axis=0)
        a, x = (r.corr_at, r.corr_xt) if r.n_beams_fit > 0 else (np.nan, np.nan)
        bnd = bool(r.boundary_hit) if r.n_beams_fit > 0 else True
        common = dict(granule_03=r.granule_03, stratum=r.stratum, filter=r['filter'], window=r.wkind, fit=r.fit,
                      gt=r['gt'], boundary=bnd, failed=r.n_beams_fit == 0, n_sel=r.n_photons_sel)
        for _, q in ref.iterrows():
            loc.append(dict(common, d_at=a - q.m1_corr_at, d_xt=x - q.m1_corr_xt,
                            dc_at=a - s0[0] - q.m1_corr_at, dc_xt=x - s0[1] - q.m1_corr_xt,
                            z_at=-q.m1_corr_at, z_xt=-q.m1_corr_xt))
        wt = ref['n_photons'].to_numpy(float)
        ma, mx = np.average(ref.m1_corr_at, weights=wt), np.average(ref.m1_corr_xt, weights=wt)
        avg.append(dict(common, als_at=ma, als_xt=mx, fab_at=a, fab_xt=x, d_at=a - ma, d_xt=x - mx,
                        dc_at=a - s0[0] - ma, dc_xt=x - s0[1] - mx, z_at=-ma, z_xt=-mx))
    loc, avg = pd.DataFrame(loc), pd.DataFrame(avg)
    order = ['poland', 'third_with_poland', 'third_no_poland', 'full']
    tabs = []
    for name, d in [('average', avg), ('local', loc)]:
        for (fit_, filt, win), g in d.groupby(['fit', 'filter', 'window']):
            ok = ~g.boundary
            base = dict(score=name, fit=fit_, filter=filt, window=win, windows=len(g),
                        failed_or_boundary=float(g.boundary.mean()))
            tabs.append(_stats(g.d_at[ok], g.d_xt[ok], dict(base, corrected=False)))
            tabs.append(_stats(g.dc_at[ok], g.dc_xt[ok], dict(base, corrected=True)))
            tabs.append(_stats(g.z_at[ok], g.z_xt[ok], dict(base, corrected='no correction')))
    t = pd.DataFrame(tabs)
    t['window'] = pd.Categorical(t.window, order, ordered=True)
    t = t.sort_values(['score', 'fit', 'filter', 'window']).reset_index(drop=True)
    t.to_csv(R / 'stage3_fullgranule.csv', index=False)
    gj = avg[avg.fit == 'joint'].copy()
    gj.round(3).to_csv(R / 'stage3_granules.csv', index=False)
    info = w[w.fit == 'joint'].groupby(['filter', 'window'])[['span_km', 'n_photons_land', 'n_photons_sel',
                                                             'slope_med']].median()
    cols = ['score', 'fit', 'filter', 'window', 'corrected', 'windows', 'failed_or_boundary', 'n',
            'rmse_at', 'rmse_xt', 'rsd_at', 'rsd_xt', 'med_at', 'med_xt', 'within2m']
    txt = ['STAGE 3  full granules; diff = FABDEM shift - ALS (Poland passes) shift (m)',
           'windows (median over granules):\n' + info.round(1).to_string(),
           '\n' + t[t.fit == 'joint'][cols].round(2).to_string(index=False),
           '\nper granule, joint fit, vs ALS granule mean (m):',
           gj.pivot_table(index=['granule_03', 'stratum'], columns=['filter', 'window'],
                          values=['d_at', 'd_xt']).round(2).to_string()]
    (R / 'summary_stage3.txt').write_text('\n'.join(txt) + '\n')
    print('\n'.join(txt))

    # ---- figure: FABDEM vs ALS granule mean, joint fits
    style()
    fig, axes = plt.subplots(2, 2, figsize=(10, 9.4), sharex=True, sharey=True)
    marks = {'poland': ('o', '#2a78d6', 'Poland part'), 'full': ('s', '#eb6834', 'whole granule'),
             'third_no_poland': ('^', '#52514e', 'third without Poland')}
    for i, filt in enumerate(['none', 'steep_open']):
        for j, comp in enumerate(['at', 'xt']):
            ax = axes[i, j]
            for win, (mk, col, lab) in marks.items():
                g = gj[(gj['filter'] == filt) & (gj.window == win)]
                okb = ~g.boundary
                ax.scatter(g[f'als_{comp}'][okb], g[f'fab_{comp}'][okb], marker=mk, s=34, color=col,
                           edgecolor='white', lw=0.6, label=lab, zorder=3)
            ax.plot([-8, 8], [-8, 8], color=INK2, lw=0.8)
            ax.axhline(0, color=INK2, lw=0.4); ax.axvline(0, color=INK2, lw=0.4)
            ax.set_xlim(-8, 8); ax.set_ylim(-11, 11)
            ax.set_title(f"{'Along' if comp == 'at' else 'Cross'}-track, "
                         f"{'all ground photons' if filt == 'none' else 'steep open ground only'}",
                         loc='left', color=INK)
            if i == 1:
                ax.set_xlabel('ALS shift, mean of Poland passes (m)')
            if j == 0:
                ax.set_ylabel('FABDEM shift (m)')
    axes[0, 0].legend(fontsize=8, loc='upper left')
    fig.suptitle('Whole-granule FABDEM fits vs the ALS answer (joint fit, boundary hits dropped)',
                 x=0.01, ha='left', color=INK)
    fig.tight_layout(); fig.savefig(R / 'fig_stage3_scatter.png', dpi=150); plt.close(fig)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

def run_one(cfg_path, row, stages):
    S = setup(load_config(cfg_path))
    stem = Path(row['granule_03']).stem
    t0 = time.time()
    ph = photons(S, row)
    if ph.empty:
        return stem, 'no photons'
    for st in stages:
        f = S['out'] / 'parts' / f'{st}_{stem}.parquet'
        if st == 'matched':
            P, B = matched(S, row, ph)
            P.to_parquet(f); B.to_parquet(S['out'] / 'parts' / f'matchedbeams_{stem}.parquet')
        elif st == 'control':
            control(S, row, ph).to_parquet(f)
        elif st == 'sweep':
            sweep(S, row, ph).to_parquet(f)
        elif st == 'fullgranule':
            fullgranule(S, row, ph).to_parquet(f)
    return stem, f'{time.time() - t0:.0f} s'


def collect(S):
    for st, name in [('matched', 'matched_passes'), ('matchedbeams', 'matched_beams'),
                     ('control', 'control'), ('sweep', 'sweep'), ('fullgranule', 'fullgranule')]:
        parts = sorted((S['out'] / 'parts').glob(f'{st}_*.parquet'))
        if parts:
            pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True).to_parquet(
                S['out'] / f'{name}.parquet')
            print(f'  {name}: {len(parts)} granules')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['pick', 'photons', 'matched', 'control', 'sweep', 'all',
                                       'download_full', 'fullgranule', 'collect', 'review', 'review_full'])
    ap.add_argument('--config', required=True)
    ap.add_argument('--jobs', type=int, default=10)
    ap.add_argument('--only', default=None, help='substring filter on granule name')
    args = ap.parse_args()
    S = setup(load_config(args.config))
    if args.stage == 'pick':
        pick(S); return
    if args.stage == 'collect':
        collect(S); return
    if args.stage == 'review':
        review(S); return
    if args.stage == 'review_full':
        review_full(S); return
    sel = pd.read_csv(S['out'] / 'pick.csv')
    if args.only:
        sel = sel[sel.granule_03.str.contains(args.only)]
    if args.stage == 'download_full':
        download_full(S, sel.to_dict('records')); return
    stages = {'photons': [], 'all': ['control', 'matched', 'sweep']}.get(args.stage, [args.stage])
    rows = sel.to_dict('records')
    with ProcessPoolExecutor(min(args.jobs, len(rows))) as ex:
        futs = {ex.submit(run_one, args.config, r, stages): r['granule_03'] for r in rows}
        for f in as_completed(futs):
            try:
                stem, msg = f.result()
                print(f"[{time.strftime('%H:%M:%S')}] {stem}: {msg}", flush=True)
            except Exception:
                print(f'FAILED {futs[f]}\n{traceback.format_exc()}', flush=True)
    collect(S)


if __name__ == '__main__':
    main()
