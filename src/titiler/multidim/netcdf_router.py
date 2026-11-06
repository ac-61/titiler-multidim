"""Router for NetCDF files with curvilinear or regular grids (EMIT/AVIRIS).

Exposes tile, info, and point-query endpoints backed by :class:`NetCDFTiler`,
which handles curvilinear grids (2D lat/lon geolocation), GLT fast-indexing,
and regular grids in projected CRS.
"""
import logging
import os
import threading
from collections import OrderedDict
from concurrent.futures import Future
from urllib.parse import unquote, urlparse

import morecantile
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from titiler.multidim.netcdf_tiler import NetCDFTiler

logger = logging.getLogger(__name__)

router = APIRouter()


_TILER_CACHE_SIZE = max(1, int(os.environ.get('NETCDF_TILER_CACHE_SIZE', '32')))
_tilers: "OrderedDict[str, NetCDFTiler]" = OrderedDict()
_building: "dict[str, Future]" = {}
_tilers_lock = threading.Lock()


def get_netcdf_tiler(filepath: str) -> NetCDFTiler:
    """
    Cached NetCDF tiler instances.

    Opening a file takes seconds, and a map asks for a screenful of tiles at
    once. Requests for a file that is already being opened wait for that one
    open instead of each doing their own. A tiler whose signed archive URL is
    close to expiring is rebuilt. A failed open is not cached.
    """
    with _tilers_lock:
        tiler = _tilers.get(filepath)
        if tiler is not None and not tiler.is_stale():
            _tilers.move_to_end(filepath)
            return tiler
        if tiler is not None:
            del _tilers[filepath]
            logger.info(f"Rebuilding tiler with an expiring signed URL: {filepath}")
        pending = _building.get(filepath)
        owner = pending is None
        if owner:
            pending = _building[filepath] = Future()

    if not owner:
        return pending.result()

    try:
        tiler = NetCDFTiler(filepath)
    except BaseException as e:
        with _tilers_lock:
            del _building[filepath]
        pending.set_exception(e)
        raise
    with _tilers_lock:
        _tilers[filepath] = tiler
        while len(_tilers) > _TILER_CACHE_SIZE:
            _tilers.popitem(last=False)
        del _building[filepath]
    pending.set_result(tiler)
    return tiler


def _resolve_filepath(url: str) -> str:
    """Convert an MMGIS localhost /Missions URL to a filepath, else pass through."""
    filepath = url
    if url.startswith('http://localhost') or url.startswith('http://127.0.0.1'):
        parsed = urlparse(url)
        url_path = unquote(parsed.path)
        if url_path.startswith('/Missions'):
            cwd = os.getcwd()
            mmgis_root = os.path.abspath(os.path.join(cwd, '..', '..'))
            filepath = os.path.join(mmgis_root, url_path.lstrip('/'))
    return filepath


@router.get("/netcdf/info")
def netcdf_info(url: str):
    """
    Get metadata and bounds for NetCDF file with curvilinear or regular grid

    Args:
        url: URL or path to NetCDF file

    Returns:
        JSON with bounds, variables, grid type, etc.
    """
    try:
        filepath = _resolve_filepath(url)

        # Get tiler instance
        tiler = get_netcdf_tiler(filepath)

        # Get bounds in WGS84
        if tiler.grid_type in ('curvilinear', 'regular_latlon'):
            bounds = tiler.get_bounds()  # Returns (min_lon, min_lat, max_lon, max_lat)
        elif tiler.grid_type == 'regular':
            # Transform UTM bounds to WGS84
            from pyproj import Transformer
            transformer = Transformer.from_crs(tiler.crs, 'EPSG:4326', always_xy=True)

            min_e, max_e = float(tiler.easting.min()), float(tiler.easting.max())
            min_n, max_n = float(tiler.northing.min()), float(tiler.northing.max())

            sw_lon, sw_lat = transformer.transform(min_e, min_n)
            ne_lon, ne_lat = transformer.transform(max_e, max_n)

            bounds = (sw_lon, sw_lat, ne_lon, ne_lat)

        # Get available variables
        variables = list(tiler.dataset.data_vars.keys())

        response = {
            "grid_type": tiler.grid_type,
            "crs": tiler.crs if tiler.grid_type == 'regular' else 'EPSG:4326',
            "bounds": bounds,  # [min_lon, min_lat, max_lon, max_lat] in WGS84
            "variables": variables,
            "dimensions": dict(tiler.dataset.dims),
            "has_glt": getattr(tiler, 'has_glt', False),
        }

        # Add wavelength metadata if available
        if tiler.wavelengths is not None:
            response["wavelengths"] = tiler.wavelengths.tolist()
            response["num_bands"] = len(tiler.wavelengths)
        if tiler.fwhm is not None:
            response["fwhm"] = tiler.fwhm.tolist()

        # Add elevation info if available
        if tiler.elev is not None:
            response["has_elevation"] = True

        return response

    except Exception as e:
        logger.error(f"Error getting NetCDF info: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/netcdf/point")
def netcdf_point_query(url: str, lon: float, lat: float, variable: str, group: str = None):
    """
    Query spectral data at a specific lat/lon point from a NetCDF file.

    Args:
        url: URL or path to NetCDF file
        lon: Longitude in decimal degrees
        lat: Latitude in decimal degrees
        variable: Variable name to query (e.g., "reflectance", "radiance")
        group: Optional group name (not currently used, reserved for future)

    Returns:
        JSON with:
            - wavelengths: list of wavelengths (nm)
            - values: list of spectral values at this location
            - units: unit string (e.g., "reflectance", "radiance")
            - location: {"lon": lon, "lat": lat}
            - pixel: {"x": pixel_x, "y": pixel_y}
    """
    try:
        filepath = _resolve_filepath(url)

        logger.info(f"Point query: url={url}, lon={lon}, lat={lat}, variable={variable}")

        # Get tiler instance (cached)
        tiler = get_netcdf_tiler(filepath)

        # Query the point
        result = tiler.query_point(lon, lat, variable)

        return result

    except ValueError as e:
        logger.error(f"ValueError in point query: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error querying NetCDF point: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/netcdf/tiles/{tileMatrixSetId}/{z}/{x}/{y}.png")
def netcdf_tile(
    tileMatrixSetId: str,
    z: int,
    x: int,
    y: int,
    url: str,
    variable: str,
    bidx: int = 0,
    rescale_min: float = None,
    rescale_max: float = None,
    buffer: int = 4,
):
    """
    Generate tiles for NetCDF files with curvilinear or regular grids

    Args:
        tileMatrixSetId: TileMatrixSet ID (e.g., "WebMercatorQuad", "WGS1984Quad")
        z: Zoom level
        x: Tile X coordinate
        y: Tile Y coordinate
        url: URL or path to NetCDF file
        variable: Variable name to render (required)
        bidx: Band index for 3D variables (default: 0)
        rescale_min: Minimum value for color scaling (optional, auto-computed if not provided)
        rescale_max: Maximum value for color scaling (optional, auto-computed if not provided)
        buffer: Buffer size in pixels to prevent tile seams (default: 4)
    """
    try:
        # Validate TileMatrixSet
        try:
            tms = morecantile.tms.get(tileMatrixSetId)
        except Exception:
            raise HTTPException(status_code=400, detail=f"Invalid TileMatrixSet: {tileMatrixSetId}")

        filepath = _resolve_filepath(url)

        logger.info(f"NetCDF tile request: z={z}, x={x}, y={y}, file={filepath}, var={variable}, band={bidx}, rescale=[{rescale_min}, {rescale_max}], buffer={buffer}")

        # Get tiler instance (cached)
        tiler = get_netcdf_tiler(filepath)

        # Auto-detect variable if the requested one doesn't exist
        if variable not in tiler.dataset.variables:
            # Find first spatial data variable
            spatial_vars = []
            for var_name in tiler.dataset.data_vars:
                var = tiler.dataset[var_name]
                if tiler.grid_type == 'regular':
                    if 'x' in var.dims and 'y' in var.dims:
                        spatial_vars.append(var_name)
                elif tiler.grid_type == 'regular_latlon':
                    if 'lat' in var.dims and 'lon' in var.dims:
                        spatial_vars.append(var_name)
                elif tiler.grid_type == 'curvilinear':
                    if 'downtrack' in var.dims and 'crosstrack' in var.dims:
                        spatial_vars.append(var_name)

            if spatial_vars:
                old_variable = variable
                variable = spatial_vars[0]
                logger.info(f"Variable auto-detected: '{variable}' (requested '{old_variable}' not found)")
            else:
                raise ValueError(f"Variable '{variable}' not found and no spatial variables available")

        # Generate tile
        tile_bytes = tiler.generate_tile(
            x, y, z, variable,
            band_idx=bidx,
            rescale_min=rescale_min,
            rescale_max=rescale_max,
            buffer_pixels=buffer,
            tileMatrixSetId=tileMatrixSetId
        )

        return Response(content=tile_bytes, media_type="image/png")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating NetCDF tile: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
