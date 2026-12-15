#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Aug  1 12:36:17 2025

@author: ejguenther
"""

import pandas as pd
import numpy as np
import laspy
import shapely
from shapely.geometry import LineString
from pyproj import Transformer
from matplotlib.path import Path
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from tqdm import tqdm
import os

from phoreal.geo.geographic_utils import find_utm_zone_epsg
from phoreal.geo.datum_transforms import convert_3d_nad83_to_wgs84, get_geoid_height
from phoreal.analysis import normalize_heights


# Constants for the analysis
DECIMATION = 10         # Downsample lidar points by this factor
ICESAT2BUFFER = 100    # Buffer around ICESat-2 gt to find ALS tiles
CROSSTRACK_LIMIT = 25  # Final crosstrack distance filter in meters
BBOX_BUFFER = 150      # Buffer around the trimmed line for coarse filtering


def downsample_by_distance(df, resolution_m=50, dist_col='alongtrack'):
    """
    Downsamples a dataframe by grouping points into spatial bins based on 
    along-track distance. Returns one point per 'resolution_m' segment.
    """
    # Create a bin ID for every row based on integer division of distance
    # e.g., 102m // 50 = bin 2
    bin_ids = (df[dist_col] // resolution_m).astype(int)
    
    # Drop duplicates based on this bin ID, keeping the first point in each bin
    # This is much faster than a full groupby().first()
    return df.loc[~bin_ids.duplicated()]

def prepare_icesat2_track(df_seg, utm_epsg, resolution_m=None):
    """Prepares the ICESat-2 ground track data by creating a projected LineString."""
    
    # Simplify Data if resolution is requested (and there is enough data to warrant it)
    df_seg_ds = df_seg
    if resolution_m is not None and len(df_seg) > 100:
        df_seg_ds = downsample_by_distance(df_seg, resolution_m=resolution_m)

    # Extract data, skipping points for performance if needed
    lon = df_seg_ds['longitude'].values
    lat = df_seg_ds['latitude'].values
    at_dist = df_seg_ds['alongtrack'].values
    
    # Project latitude and longitude to the specified UTM zone
    transformer = Transformer.from_crs("EPSG:4326", utm_epsg, always_xy=True)
    is2_x, is2_y = transformer.transform(lon, lat)
    
    is2_line = LineString(zip(is2_x, is2_y))
    return is2_line, is2_x, is2_y, at_dist

def estimate_signed_crosstrack(points_xy, line):
    """Calculates signed cross-track distance for points relative to a line."""
    if line.is_empty or len(line.coords) < 2:
        return np.array([np.nan] * len(points_xy))
        
    unsigned_dist = shapely.distance(shapely.points(points_xy), line)
    
    p1, p2 = np.array(line.coords[0]), np.array(line.coords[-1])
    line_vec = p2 - p1
    point_vecs = points_xy - p1
    
    cross_product_z = line_vec[0] * point_vecs[:, 1] - line_vec[1] * point_vecs[:, 0]
    return np.sign(cross_product_z) * unsigned_dist


def estimate_alongtrack(points_xy, line, line_x, line_y, line_at_dist):
    """Estimates along-track distance by projecting points onto the line."""
    # Project points onto the detailed, vertex-filtered line
    projected_dist_on_line = shapely.line_locate_point(line, shapely.points(points_xy))
    
    # Create the distance array for the vertices of the trimmed line itself
    line_vertex_dist = shapely.line_locate_point(line, shapely.points(line_x, line_y))
    
    # Interpolate to find the original along-track distance
    return np.interp(projected_dist_on_line, line_vertex_dist, line_at_dist)
    
def process_lidar_tile(tile_info, is2_line, is2_x, is2_y, is2_at, utm_epsg,
                       decimation=DECIMATION, crosstrack_limit=CROSSTRACK_LIMIT,
                       bbox_buffer=BBOX_BUFFER, keep_classes=None):
    """
    Processes a single lidar tile to extract points along the ICESat-2 track.
    This function is designed to be run in parallel.

    decimation: keep every Nth lidar point (1 = keep all).
    crosstrack_limit: keep points with |crosstrack| below this (m). Must exceed
        the offset search range plus the interpolation margin.
    bbox_buffer: buffer (m) used to trim the track to the tile and pre-filter.
    keep_classes: if given, only points with these ASPRS classes are kept
        (applied before decimation, e.g. [2] for ground only).
    """
    # try:
    file_name, tile_geom = tile_info
    # file_name = tile_info.file_name
    # tile_geom = tile_info.geometry.buffer(100)
    base_name = os.path.basename(file_name)
    
    # 1. Read and project lidar data
    las = laspy.read(file_name)
    if keep_classes is not None:
        las.points = las.points[np.isin(np.asarray(las.classification), keep_classes)]
    transformer = Transformer.from_crs(las.header.parse_crs(), utm_epsg, always_xy=True)
    x_coords, y_coords = transformer.transform(las.x[::decimation], las.y[::decimation])
    points_xy = np.column_stack((x_coords, y_coords))
    
    # Read other las info to close the lasfile
    z = np.array(las.z)
    classification = np.array(las.classification)
    intensity = np.array(las.intensity)
    number_of_returns = np.array(las.number_of_returns)
    return_num = np.array(las.return_num)
    # scan_angles = np.array(las.scan_angle)



    # 2. Trim the ICESat-2 line to the buffered tile extent for local analysis
    trimmed_line = is2_line.intersection(tile_geom.buffer(bbox_buffer))
    if trimmed_line.is_empty:
        return pd.DataFrame() # Return empty if no intersection

    # 3. Perform a fast bounding box pre-filter on lidar points
    min_x, min_y, max_x, max_y = trimmed_line.bounds
    bbox_filter = (
        (points_xy[:, 0] >= min_x - bbox_buffer) & (points_xy[:, 0] <= max_x + bbox_buffer) &
        (points_xy[:, 1] >= min_y - bbox_buffer) & (points_xy[:, 1] <= max_y + bbox_buffer)
    )
    candidate_points_xy = points_xy[bbox_filter]
    if len(candidate_points_xy) == 0:
        return pd.DataFrame()

    # 4. Calculate signed cross-track distance and filter
    crosstrack_dist = estimate_signed_crosstrack(candidate_points_xy, trimmed_line)
    crosstrack_mask = np.abs(crosstrack_dist) < crosstrack_limit
    
    final_points_xy = candidate_points_xy[crosstrack_mask]
    if len(final_points_xy) == 0:
        return pd.DataFrame()
        
    # 5. Get vertices of the ICESat-2 line that are within the tile's buffered extent
    polygon_path = Path(np.array(tile_geom.buffer(bbox_buffer).exterior.coords))
    original_vertices = np.vstack((is2_x, is2_y)).T
    is_inside_mask = polygon_path.contains_points(original_vertices)
    # Also keep the vertex just before and after each inside run, so a track
    # that only clips a tile corner still gives a line (>= 2 vertices) that
    # spans the tile's points.
    grown = is_inside_mask.copy()
    grown[1:] |= is_inside_mask[:-1]
    grown[:-1] |= is_inside_mask[1:]
    is_inside_mask = grown
    if is_inside_mask.sum() < 2:
        return pd.DataFrame()

    trimmed_is2_x, trimmed_is2_y = is2_x[is_inside_mask], is2_y[is_inside_mask]
    trimmed_is2_at = is2_at[is_inside_mask]
    trimmed_line_from_vertices = LineString(zip(trimmed_is2_x, trimmed_is2_y))
    
    # 6. Calculate along-track distance for the final points
    if len(final_points_xy) > 0:
        alongtrack_dist = estimate_alongtrack(final_points_xy, trimmed_line_from_vertices, 
                                                trimmed_is2_x, trimmed_is2_y, trimmed_is2_at)
    

        # 7. Create the final DataFrame for this tile
        df_tile = pd.DataFrame({
            'x': final_points_xy[:, 0],
            'y': final_points_xy[:, 1],
            'z': z[::decimation][bbox_filter][crosstrack_mask],
            'classification': classification[::decimation][bbox_filter][crosstrack_mask],
            'intensity': intensity[::decimation][bbox_filter][crosstrack_mask],
            'number_of_returns': number_of_returns[::decimation][bbox_filter][crosstrack_mask],
            'return_num': return_num[::decimation][bbox_filter][crosstrack_mask],
            # 'scan_angles': scan_angles[::decimation][bbox_filter][crosstrack_mask],
            'crosstrack': crosstrack_dist[crosstrack_mask],
            'alongtrack': alongtrack_dist,
            'file': base_name
        })
    else:
        # 7. Create the final DataFrame for this tile
        df_tile = pd.DataFrame({
            'x': [],
            'y': [],
            'z': [],
            'classification': [],
            'intensity': [],
            'number_of_returns': [],
            'return_num': [],
            # 'scan_angles': [],
            'crosstrack': [],
            'alongtrack': [],
            'file': []
        })
    # except:
    #     print(f"Failed to process tile: {base_name}")
    #     df_tile = pd.DataFrame({
    #         'x': [],
    #         'y': [],
    #         'z': [],
    #         'classification': [],
    #         'intensity': [],
    #         'crosstrack': [],
    #         'alongtrack': [],
    #         'file': []
    #     })
    return df_tile

def create_als_swath(extent_gdf, df_seg, num_workers = 8, utm_epsg=None,
                     decimation=DECIMATION, crosstrack_limit=CROSSTRACK_LIMIT,
                     is2_buffer=ICESAT2BUFFER, bbox_buffer=BBOX_BUFFER,
                     keep_classes=None):
    """
    Generates a swath of lidar points along an ICESat-2 ground track by
    processing lidar tiles in parallel.

    utm_epsg: working projection ("EPSG:326NN"). If None, uses the UTM zone of
        the first tile (legacy behaviour). The value used is stored in
        ``swath.attrs['utm_epsg']``.
    decimation, crosstrack_limit, bbox_buffer: see ``process_lidar_tile``.
    is2_buffer: buffer (m) around the track used to select tiles.
    keep_classes: see ``process_lidar_tile``.
    """
    if utm_epsg is None:
        # Legacy: UTM zone from the first tile's location
        utm_epsg = find_utm_zone_epsg(extent_gdf.iloc[0].lat_min, extent_gdf.iloc[0].lon_min)
    extent_gdf = extent_gdf.to_crs(utm_epsg) # Convert extent to UTM

    # Prepare the ICESat-2 track once
    is2_line, is2_x, is2_y, is2_at = prepare_icesat2_track(df_seg, utm_epsg, resolution_m=50)

    # Spatially select lidar tiles that intersect the ground track
    intersecting_tiles = extent_gdf[extent_gdf.intersects(is2_line.buffer(is2_buffer))]
    
    # Create a list of tuples (file_name, geometry) to iterate over
    tiles_to_process = list(zip(intersecting_tiles['file_name'], intersecting_tiles['geometry']))

    df_list = []
    if num_workers <= 1:
        print("Processing [1 worker]")
        for i in tqdm(range(len(tiles_to_process)), desc="Processing Tiles:"):
            df_tile = process_lidar_tile(tiles_to_process[i], is2_line, is2_x, is2_y, is2_at, utm_epsg,
                                         decimation=decimation, crosstrack_limit=crosstrack_limit,
                                         bbox_buffer=bbox_buffer, keep_classes=keep_classes)
            
            if not df_tile.empty:
                df_list.append(df_tile)            
        
    else:
        # Use a ProcessPoolExecutor to run the processing in parallel
        # `partial` is used to "pre-fill" the arguments that are the same for every tile
        
        worker_func = partial(process_lidar_tile, 
                              is2_line=is2_line, 
                              is2_x=is2_x, 
                              is2_y=is2_y, 
                              is2_at=is2_at, 
                              utm_epsg=utm_epsg,
                              decimation=decimation,
                              crosstrack_limit=crosstrack_limit,
                              bbox_buffer=bbox_buffer,
                              keep_classes=keep_classes)
    
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            # executor.map applies the worker function to each item in the list
            results = executor.map(worker_func, tiles_to_process)
            # for df_tile in results:
            print(f"Processing [{num_workers} workers]")
            for df_tile in tqdm(results, total=len(tiles_to_process), desc=f"Processing Tiles:"):
                if not df_tile.empty:
                    df_list.append(df_tile)

    if not df_list:
        swath = pd.DataFrame()
    else:
        # Concatenate results from all processed tiles into a single DataFrame
        swath = pd.concat(df_list, ignore_index=True)
    swath.attrs['utm_epsg'] = utm_epsg
    return swath


def transform_als_swath(als_swath, 
    utm_epsg, 
    source_geoid_file=None,
    target_geoid_file=None, 
    input_units='meters', 
    source_datum='nad83'):
    """
    Converts swath heights to WGS84 ellipsoidal heights (``ellip_h``) and adds
    lat/lon.

    source_datum: 'nad83' applies the NAD83 -> WGS84 shift. None (or 'wgs84' /
        'itrf') means the input is already WGS84/ITRF; no datum shift applied.
    source_geoid_file: geoid raster to convert orthometric -> ellipsoidal.
        None means ``z`` is already ellipsoidal.
    utm_epsg: projection of x/y. If None, taken from ``als_swath.attrs``.
    """
    if utm_epsg is None:
        utm_epsg = als_swath.attrs.get('utm_epsg')
        if utm_epsg is None:
            raise ValueError("utm_epsg not given and not found in als_swath.attrs")

    # Standardize Units (Feet -> Meters)
    # It is critical to do this before normalization so relative heights are in meters
    if input_units == 'feet':
        als_swath['z'] = als_swath['z'] * 0.3048

    # Normalize Heights (Relative to ground/water)
    # Note: Logic assumes 'z' is now in meters
    if 40 in np.unique(als_swath.classification):
        als_swath['h_topobathy_norm'] = normalize_heights( 
            als_swath, class_field='classification', ground_class=[2, 40], target_height='z'
        )
    als_swath['h_norm'] = normalize_heights(
        als_swath, class_field='classification', ground_class=[2, 41], target_height='z'
    )

    # Coordinate Transformation (XY -> Lat/Lon)
    # Extracts EPSG code safely (handles "EPSG:1234" vs "1234")
    epsg_code = int(str(utm_epsg).split(':')[-1])
    transformer = Transformer.from_crs(epsg_code, 4326, always_xy=True)
    
    als_lon, als_lat = transformer.transform(als_swath.x.values, als_swath.y.values)
    als_swath['latitude'] = als_lat
    als_swath['longitude'] = als_lon

    # Vertical Datum Pipeline
    # A. Orthometric (Source) -> Ellipsoid (Source)
    if source_geoid_file is not None:
        source_geoid_offset = get_geoid_height(als_lon, als_lat, source_geoid_file)
        als_swath['ellip_h'] = als_swath.z + source_geoid_offset
    else:
        als_swath['ellip_h'] = als_swath.z

    # B. Datum Shift: Ellipsoid (NAD83) -> Ellipsoid (WGS84)
    if source_datum is not None and source_datum.lower() == 'nad83':
        _, _, als_swath['ellip_h'] = convert_3d_nad83_to_wgs84(
            als_lon, als_lat, als_swath['ellip_h']
        )
    
    # C. Ellipsoid (WGS84) -> Orthometric (Target/EGM2008)
    if target_geoid_file is not None:
        target_geoid_offset = get_geoid_height(als_lon, als_lat, target_geoid_file)
        als_swath['ortho_h'] = als_swath.ellip_h - target_geoid_offset

    # Reassign all veg class 4 points as veg class 3
    if (als_swath['classification'] == 4).any():
        als_swath.loc[als_swath['classification'] == 4, 'classification'] = 3

    # Reassign all veg class 5 points as veg class 3
    if (als_swath['classification'] == 5).any():
        als_swath.loc[als_swath['classification'] == 5, 'classification'] = 3

    # Reassign unclassified to vegetation only if ground is labeled
    if (als_swath['classification'] == 2).any() and not als_swath['classification'].isin([3, 4, 5]).any():
        als_swath.loc[als_swath['classification'] == 1, 'classification'] = 3

    return als_swath

def get_als_swath_and_transform(
    extent_gdf, 
    df_seg, 
    utm_epsg, 
    source_geoid_file=None,
    target_geoid_file=None, 
    input_units='meters', 
    source_datum='nad83'
):
    """
    Generates an ALS swath, normalizes heights, and transforms vertical datums 
    to a standard WGS84/EGM2008 reference.

    Args:
        extent_gdf (GeoDataFrame): Extent for the swath creation.
        df_seg (DataFrame): Segmented ICESat-2 data (reference track).
        utm_epsg (str): EPSG code for the local projection (e.g., 'EPSG:32617').
        source_geoid_file (str): Path to local geoid model (e.g., Geoid12B) to get to Ellipsoid.
        target_geoid_file (str): Path to global geoid model (e.g., EGM2008) to get to Orthometric.
        input_units (str): 'meters' or 'feet'. Converts input 'z' to meters if 'feet'.
        source_datum (str): 'nad83' or 'wgs84'. If 'nad83', triggers conversion.

    Returns:
        pd.DataFrame: Processed ALS swath or None if empty.
    """
    
    # Create Swath
    als_swath = create_als_swath(extent_gdf, df_seg)
    
    if len(als_swath) == 0:
        return None

    als_swath = transform_als_swath(als_swath, 
    utm_epsg, 
    source_geoid_file,
    target_geoid_file, 
    input_units, 
    source_datum)

    
    return als_swath

# --------------------------------------------------------------------------- #
# DTM (raster) swath
# --------------------------------------------------------------------------- #
#
# Same along/cross-track frame and output columns as the LAZ swath, built
# from gridded DTM pixels instead of ground points. One call handles several
# beams of a granule, so each DTM tile is read once.

def project_points_to_track(points_xy, tile_geom, is2_line, is2_x, is2_y, is2_at,
                            crosstrack_limit=CROSSTRACK_LIMIT, bbox_buffer=BBOX_BUFFER):
    """
    Steps 2-6 of ``process_lidar_tile`` for arbitrary points: trim the track to
    the buffered tile, keep points with |crosstrack| < crosstrack_limit, and
    compute their along-track distance.

    Returns (index into points_xy, crosstrack, alongtrack); empty arrays if
    the track does not cross the tile.
    """
    empty = (np.array([], dtype=int), np.array([]), np.array([]))
    trimmed_line = is2_line.intersection(tile_geom.buffer(bbox_buffer))
    if trimmed_line.is_empty:
        return empty
    min_x, min_y, max_x, max_y = trimmed_line.bounds
    cand = np.flatnonzero(
        (points_xy[:, 0] >= min_x - bbox_buffer) & (points_xy[:, 0] <= max_x + bbox_buffer) &
        (points_xy[:, 1] >= min_y - bbox_buffer) & (points_xy[:, 1] <= max_y + bbox_buffer))
    if len(cand) == 0:
        return empty
    # Cheap pre-filter: perpendicular distance to the trimmed line's chord.
    # The track is nearly straight within a tile; the margin covers its
    # curvature, and the exact shapely distance below decides.
    coords = np.asarray(trimmed_line.coords) if trimmed_line.geom_type == 'LineString' else \
        np.vstack([np.asarray(g.coords) for g in getattr(trimmed_line, 'geoms', [])])
    if len(coords) >= 2:
        p1, p2 = coords[0], coords[-1]
        v = p2 - p1
        n = np.hypot(*v)
        if n > 0:
            d = np.abs(v[0] * (points_xy[cand, 1] - p1[1]) - v[1] * (points_xy[cand, 0] - p1[0])) / n
            cand = cand[d < crosstrack_limit + 25.0]
            if len(cand) == 0:
                return empty
    xt = estimate_signed_crosstrack(points_xy[cand], trimmed_line)
    keep = np.abs(xt) < crosstrack_limit
    cand, xt = cand[keep], xt[keep]
    if len(cand) == 0:
        return empty

    polygon_path = Path(np.array(tile_geom.buffer(bbox_buffer).exterior.coords))
    inside = polygon_path.contains_points(np.vstack((is2_x, is2_y)).T)
    grown = inside.copy()
    grown[1:] |= inside[:-1]
    grown[:-1] |= inside[1:]
    if grown.sum() < 2:
        return empty
    tx, ty, tat = is2_x[grown], is2_y[grown], is2_at[grown]
    at = estimate_alongtrack(points_xy[cand], LineString(zip(tx, ty)), tx, ty, tat)
    # Points beyond either end of the whole track project onto the end vertex
    # (clamped along-track, radial "cross-track"); drop them.
    inside = (at > is2_at.min() + 0.5) & (at < is2_at.max() - 0.5)
    return cand[inside], xt[inside], at[inside]


def dtm_path_for(laz_file, dtm_dir):
    """<dtm_dir>/<laz basename without .laz>_dtm.tif"""
    base = os.path.basename(laz_file)
    return os.path.join(dtm_dir, base[:-4] + '_dtm.tif')


def _read_dtm_pixels(dtm_file, utm_epsg):
    """Pixel centres (x, y) and values of a DTM tile, nodata dropped."""
    import rasterio
    with rasterio.open(dtm_file) as r:
        if r.crs is not None and r.crs.to_epsg() != int(str(utm_epsg).split(':')[-1]):
            raise ValueError(f"{dtm_file}: CRS {r.crs} != {utm_epsg}")
        a = r.read(1)
        nodata = r.nodata
        rows, cols = np.nonzero(~np.isnan(a) if nodata is None else (a != nodata) & ~np.isnan(a))
        xs, ys = rasterio.transform.xy(r.transform, rows, cols, offset='center')
    return np.column_stack((np.asarray(xs), np.asarray(ys))), a[rows, cols].astype(np.float64)


def create_dtm_swaths(extent_gdf, beams, dtm_dir, utm_epsg,
                      crosstrack_limit=CROSSTRACK_LIMIT, is2_buffer=ICESAT2BUFFER,
                      bbox_buffer=BBOX_BUFFER):
    """
    DTM swaths for several beams of one granule.

    extent_gdf: tile index with ``file_name`` (LAZ path) and geometry; the DTM
        for each tile is found with ``dtm_path_for``.
    beams: {gt: photon DataFrame with longitude, latitude, alongtrack}.
    dtm_dir: folder of ``*_dtm.tif`` tiles in ``utm_epsg``.

    Note: binning these pixel centres into a 1 m at/xt grid (create_interpolator)
    aliases when the track runs close to a raster axis (up to half a cell of
    cross-track bias). Use ``create_dtm_grids`` for offset fitting.

    Returns {gt: DataFrame} with columns alongtrack (float64), crosstrack and
    ellip_h (float32; DTM value, assumed ellipsoidal like the source LAZ) and
    classification (2). Each frame has attrs['utm_epsg'].
    """
    extent_utm = extent_gdf.to_crs(utm_epsg)
    tracks = {gt: prepare_icesat2_track(df, utm_epsg, resolution_m=50) for gt, df in beams.items()}
    sel = np.zeros(len(extent_utm), dtype=bool)
    for line, *_ in tracks.values():
        sel |= extent_utm.intersects(line.buffer(is2_buffer)).to_numpy()
    tiles = extent_utm[sel]

    parts = {gt: [] for gt in beams}
    for file_name, tile_geom in zip(tiles['file_name'], tiles['geometry']):
        dtm_file = dtm_path_for(file_name, dtm_dir)
        if not os.path.exists(dtm_file):
            continue
        pts = None
        for gt, (line, x, y, at) in tracks.items():
            if not line.intersects(tile_geom.buffer(is2_buffer)):
                continue
            if pts is None:
                pts, vals = _read_dtm_pixels(dtm_file, utm_epsg)
            idx, xt, along = project_points_to_track(pts, tile_geom, line, x, y, at,
                                                     crosstrack_limit, bbox_buffer)
            if len(idx):
                # slim columns: a national beam can have ~10M pixels
                parts[gt].append(pd.DataFrame({
                    'alongtrack': along,                      # ~1e7 m: keep float64
                    'crosstrack': xt.astype(np.float32),
                    'ellip_h': vals[idx].astype(np.float32),
                    'classification': np.int8(2)}))
    out = {}
    for gt, p in parts.items():
        df = pd.concat(p, ignore_index=True) if p else pd.DataFrame()
        df.attrs['utm_epsg'] = utm_epsg
        out[gt] = df
    return out


def _bilinear_raster(a, transform, x, y):
    """Bilinear sample of raster array ``a`` (NaN = nodata) at map coords x, y."""
    col, row = ~transform * (x, y)
    c0 = np.floor(col - 0.5).astype(np.int64); r0 = np.floor(row - 0.5).astype(np.int64)
    fc = col - 0.5 - c0; fr = row - 0.5 - r0
    out = np.full(len(x), np.nan)
    ok = (c0 >= 0) & (r0 >= 0) & (c0 + 1 < a.shape[1]) & (r0 + 1 < a.shape[0])
    c, r, u, v = c0[ok], r0[ok], fc[ok], fr[ok]
    out[ok] = (a[r, c] * (1 - u) * (1 - v) + a[r, c + 1] * u * (1 - v)
               + a[r + 1, c] * (1 - u) * v + a[r + 1, c + 1] * u * v)
    return out


def grid_track(df, utm_epsg):
    """Track vertices for along/cross-track grids: (line, x, y, at), at strictly increasing."""
    line, x, y, at = prepare_icesat2_track(df, utm_epsg, resolution_m=50)
    order = np.argsort(at)
    x, y, at = x[order], y[order], at[order]
    keep = np.concatenate([[True], np.diff(at) > 0])
    return line, x[keep], y[keep], at[keep]


def track_nodes_xy(track_xyat, a_nodes, xt_nodes):
    """
    Map grid nodes (a_nodes x xt_nodes) to UTM X, Y: along the track vertices,
    then xt along the local left normal. ``a_nodes`` must lie within the
    vertex along-track range. Returns two (len(a_nodes), len(xt_nodes)) arrays.
    """
    x, y, at = track_xyat
    bx = np.interp(a_nodes, at, x); by = np.interp(a_nodes, at, y)
    k = np.clip(np.searchsorted(at, a_nodes, side='right') - 1, 0, len(at) - 2)
    tx, ty = x[k + 1] - x[k], y[k + 1] - y[k]
    tn = np.hypot(tx, ty); tx, ty = tx / tn, ty / tn
    nx, ny = -ty, tx                       # left normal
    X = bx[:, None] + np.asarray(xt_nodes)[None, :] * nx[:, None]
    Y = by[:, None] + np.asarray(xt_nodes)[None, :] * ny[:, None]
    return X, Y


def create_sampled_grids(beams, utm_epsg, sampler, resolution, crosstrack_limit, at_pad=0.0):
    """
    Along/cross-track surface grids from any point sampler, one per beam, in the
    same frame as ``create_dtm_grids``.

    sampler(X, Y) -> z  takes flat UTM arrays and returns heights (NaN = no data);
        it is called once for all beams together.
    resolution: one step for both axes or (at_step, xt_step). Photons all sit
        at xt = 0, so the cost is piecewise linear in xt between nodes and the
        optimum snaps to them: keep xt_step small (~1 m) even for a coarse DEM.
    The grid spans each beam's photon along-track range +- ``at_pad``.

    Returns {gt: RegularGridInterpolator over (at, xt), linear, NaN outside}.
    """
    from scipy.interpolate import RegularGridInterpolator
    at_step, xt_step = (resolution, resolution) if np.isscalar(resolution) else resolution
    xt_nodes = np.arange(-np.floor(crosstrack_limit / xt_step),
                         np.floor(crosstrack_limit / xt_step) + 1) * xt_step
    parts, XY = {}, []
    for gt, df in beams.items():
        line, x, y, at = grid_track(df, utm_epsg)
        if len(at) < 2:
            continue
        lo = max(df['alongtrack'].min() - at_pad, at[0])
        hi = min(df['alongtrack'].max() + at_pad, at[-1])
        a_nodes = np.arange(np.floor(lo / at_step), np.ceil(hi / at_step) + 1) * at_step
        a_nodes = a_nodes[(a_nodes >= at[0]) & (a_nodes <= at[-1])]
        if len(a_nodes) < 2:
            continue
        X, Y = track_nodes_xy((x, y, at), a_nodes, xt_nodes)
        parts[gt] = (a_nodes, X.shape)
        XY.append((X.ravel(), Y.ravel()))
    if not parts:
        return {}
    z = sampler(np.concatenate([a for a, _ in XY]), np.concatenate([b for _, b in XY]))
    out, i = {}, 0
    for gt, (a_nodes, shape) in parts.items():
        n = shape[0] * shape[1]
        G = np.asarray(z[i:i + n], dtype=np.float64).reshape(shape)
        i += n
        out[gt] = RegularGridInterpolator((a_nodes, xt_nodes), G, method='linear',
                                          bounds_error=False, fill_value=np.nan)
    return out


def create_dtm_grids(extent_gdf, beams, dtm_dir, utm_epsg, crosstrack_limit=CROSSTRACK_LIMIT,
                     resolution=1.0, is2_buffer=ICESAT2BUFFER, bbox_buffer=BBOX_BUFFER):
    """
    DTM surfaces on regular along/cross-track grids, one per beam.

    Grid nodes (at, xt) are mapped to UTM through the beam's track (vertices
    from ``prepare_icesat2_track``; xt along the local left normal) and the
    DTM is sampled bilinearly there. Unlike binning DTM pixel centres
    (``create_dtm_swaths``), this does not alias when the track runs close
    to a raster axis.

    Returns {gt: (interpolator, ground)} where interpolator is a linear
    RegularGridInterpolator over (at, xt) with NaN outside data, and ground is
    a DataFrame of the valid nodes (alongtrack, crosstrack, ellip_h,
    classification) for terrain summaries. Each DTM tile is read once.
    """
    import rasterio
    from scipy.interpolate import RegularGridInterpolator

    extent_utm = extent_gdf.to_crs(utm_epsg)
    xt_nodes = np.arange(-np.floor(crosstrack_limit / resolution),
                         np.floor(crosstrack_limit / resolution) + 1) * resolution
    tracks, spans = {}, {}
    sel = np.zeros(len(extent_utm), dtype=bool)
    for gt, df in beams.items():
        tracks[gt] = grid_track(df, utm_epsg)
        sel |= extent_utm.intersects(tracks[gt][0].buffer(is2_buffer)).to_numpy()
    tiles = extent_utm[sel]

    # along-track range of each beam on each tile (from track vertices)
    tile_ranges = []
    for file_name, tile_geom in zip(tiles['file_name'], tiles['geometry']):
        per_beam = {}
        poly = Path(np.array(tile_geom.buffer(bbox_buffer).exterior.coords))
        for gt, (line, x, y, at) in tracks.items():
            if not line.intersects(tile_geom.buffer(is2_buffer)):
                continue
            inside = poly.contains_points(np.column_stack((x, y)))
            grown = inside.copy(); grown[1:] |= inside[:-1]; grown[:-1] |= inside[1:]
            if grown.sum() >= 2:
                per_beam[gt] = (at[grown].min(), at[grown].max())
        if per_beam:
            tile_ranges.append((file_name, per_beam))

    grids = {}
    for gt, (line, x, y, at) in tracks.items():
        lo = [r[gt][0] for _, r in tile_ranges if gt in r]
        hi = [r[gt][1] for _, r in tile_ranges if gt in r]
        if not lo:
            continue
        a0 = np.floor(min(lo) / resolution) * resolution
        n = int(np.ceil((max(hi) - a0) / resolution)) + 1
        grids[gt] = (a0, np.full((n, len(xt_nodes)), np.nan, dtype=np.float32))

    for file_name, per_beam in tile_ranges:
        dtm_file = dtm_path_for(file_name, dtm_dir)
        if not os.path.exists(dtm_file):
            continue
        with rasterio.open(dtm_file) as r:
            arr = r.read(1).astype(np.float64)
            if r.nodata is not None:
                arr[arr == r.nodata] = np.nan
            transform = r.transform
        for gt, (alo, ahi) in per_beam.items():
            line, x, y, at = tracks[gt]
            a0, G = grids[gt]
            i0 = max(int(np.floor((alo - a0) / resolution)), 0)
            i1 = min(int(np.ceil((ahi - a0) / resolution)), G.shape[0] - 1)
            a_nodes = a0 + np.arange(i0, i1 + 1) * resolution
            a_nodes = a_nodes[(a_nodes >= at[0]) & (a_nodes <= at[-1])]
            if len(a_nodes) == 0:
                continue
            X, Y = track_nodes_xy((x, y, at), a_nodes, xt_nodes)
            vals = _bilinear_raster(arr, transform, X.ravel(), Y.ravel()).reshape(X.shape)
            rows = np.round((a_nodes - a0) / resolution).astype(np.int64)
            block = G[rows]
            fill = np.isfinite(vals)
            block[fill] = vals[fill]
            G[rows] = block

    out = {}
    for gt, (a0, G) in grids.items():
        at_nodes = a0 + np.arange(G.shape[0]) * resolution
        interp = RegularGridInterpolator((at_nodes, xt_nodes), G, method='linear',
                                         bounds_error=False, fill_value=np.nan)
        ii, jj = np.nonzero(np.isfinite(G))
        ground = pd.DataFrame({'alongtrack': at_nodes[ii],
                               'crosstrack': xt_nodes[jj].astype(np.float32),
                               'ellip_h': G[ii, jj], 'classification': np.int8(2)})
        ground.attrs['utm_epsg'] = utm_epsg
        out[gt] = (interp, ground)
    return out
