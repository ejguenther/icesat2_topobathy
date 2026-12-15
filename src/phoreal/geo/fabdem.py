"""FABDEM (Forests And Buildings removed Copernicus DEM, v1-2) sampling.

Tiles are 1 x 1 degree GeoTIFFs named ``N52E020_FABDEM_V1-2.tif`` (lower-left
corner), EPSG:4326 at 1 arc-second, float32, nodata -9999, heights in metres
above the EGM2008 geoid. Pixels are point-registered (AREA_OR_POINT=Point);
GDAL/rasterio already shift the bounds by half a pixel, so bilinear sampling
through the raster transform with pixel centres at col + 0.5 is correct.

ICESat-2 ``h_ph`` is ellipsoidal: compare ``h_ph - geoid`` (ATL03
``geophys_corr/geoid``, EGM2008) with FABDEM.
"""
import math
import os

import numpy as np
from pyproj import Transformer

from phoreal.geo.dem import DemStack

SUFFIX = '_FABDEM_V1-2.tif'


def tile_name(lat, lon):
    """Tile file name containing the point (lat, lon), e.g. N52E020_FABDEM_V1-2.tif."""
    la, lo = math.floor(lat), math.floor(lon)
    return f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}{SUFFIX}"


def tiles_for(lon, lat, tile_dir):
    """Existing tile paths covering the points (deduplicated, sorted)."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    ok = np.isfinite(lon) & np.isfinite(lat)
    keys = set(zip(np.floor(lat[ok]).astype(int).tolist(), np.floor(lon[ok]).astype(int).tolist()))
    paths = [os.path.join(tile_dir, tile_name(la + 0.5, lo + 0.5)) for la, lo in sorted(keys)]
    return [p for p in paths if os.path.exists(p)]


def orthometric(h_ellipsoid, geoid):
    """Height above the geoid from ellipsoidal height and geoid undulation N: H = h - N."""
    return np.asarray(h_ellipsoid, float) - np.asarray(geoid, float)


class FabdemSampler:
    """
    Callable sampler(X, Y) -> FABDEM height (EGM2008, NaN = no data) at points
    in ``crs`` (default lon/lat). Usable with ``create_sampled_grids``.
    """

    def __init__(self, tile_dir, crs='EPSG:4326'):
        self.tile_dir = str(tile_dir)
        self.to_ll = None if str(crs).upper() in ('EPSG:4326', '4326') else \
            Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
        self.missing = set()

    def __call__(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        lon, lat = (x, y) if self.to_ll is None else self.to_ll.transform(x, y)
        paths = tiles_for(lon, lat, self.tile_dir)
        if not paths:
            return np.full(len(x), np.nan)
        # points just past a tile edge fall in the 1-pixel overlap of the neighbour
        return DemStack(paths).sample(lon, lat)['elev']


class BlockMeanSampler:
    """
    Sampler for a set of projected rasters (e.g. the 1 m ALS DTM tiles),
    degraded to ``block``-metre resolution: values on a global block lattice
    (centres at (i + 0.5) * block) are means of the fine rasters sampled every
    ``sub`` metres inside the block (>= half valid), then bilinear between
    lattice nodes. Seamless across tiles that are not on a common grid.
    ``tiles`` is a GeoDataFrame with ``path`` and geometry in the rasters' CRS.
    Used to separate the effect of resolution from FABDEM's own errors.
    """

    def __init__(self, tiles, block=30.0, sub=5.0):
        self.tiles, self.block = tiles.reset_index(drop=True), float(block)
        o = np.arange(sub / 2, block, sub) - block / 2
        self.ox, self.oy = [v.ravel() for v in np.meshgrid(o, o)]

    def fine(self, x, y):
        """Bilinear sample of the full-resolution rasters (first tile with data wins)."""
        import rasterio
        import shapely
        from phoreal.geo.dem import bilinear
        x, y = np.asarray(x, float), np.asarray(y, float)
        out = np.full(len(x), np.nan)
        idx = self.tiles.sindex.query(shapely.points(x, y), predicate='intersects')
        order = np.argsort(idx[1], kind='stable')
        pi, ti = idx[0][order], idx[1][order]
        bounds = np.flatnonzero(np.diff(ti)) + 1
        for sel, t in zip(np.split(pi, bounds), ti[np.r_[0, bounds]] if len(ti) else []):
            sel = sel[np.isnan(out[sel])]
            path = self.tiles['path'].iloc[t]
            if not len(sel) or not os.path.exists(path):
                continue
            with rasterio.open(path) as r:
                a = r.read(1).astype(np.float64)
                if r.nodata is not None:
                    a[a == r.nodata] = np.nan
                v = bilinear(a, r.transform, x[sel], y[sel])
            ok = np.isfinite(v)
            out[sel[ok]] = v[ok]
        return out

    def __call__(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        b = self.block
        u, v = x / b - 0.5, y / b - 0.5
        i0, j0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        fu, fv = u - i0, v - j0
        # pack (i, j) lattice indices into one int64 key: 1-D unique is much faster
        off = np.int64(1) << 30          # |lattice index| << 2**30 for metre coordinates
        ci = np.concatenate([i0, i0 + 1, i0, i0 + 1]) + off
        cj = np.concatenate([j0, j0, j0 + 1, j0 + 1]) + off
        keys, inv = np.unique((ci << 32) | cj, return_inverse=True)
        cx = ((keys >> 32) - off + 0.5) * b
        cy = ((keys & 0xFFFFFFFF) - off + 0.5) * b
        fs = self.fine((cx[:, None] + self.ox[None, :]).ravel(),
                       (cy[:, None] + self.oy[None, :]).ravel()).reshape(len(keys), -1)
        valid = np.isfinite(fs).sum(axis=1)
        with np.errstate(invalid='ignore'):
            node_z = np.nansum(fs, axis=1) / valid
        node_z[valid < fs.shape[1] / 2] = np.nan
        z = node_z[inv.ravel()].reshape(4, -1)
        return (z[0] * (1 - fu) * (1 - fv) + z[1] * fu * (1 - fv)
                + z[2] * (1 - fu) * fv + z[3] * fu * fv)
