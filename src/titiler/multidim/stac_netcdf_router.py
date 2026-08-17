"""Router for STAC items with NetCDF assets.

Fetches STAC items, extracts NetCDF asset hrefs, and routes to NetCDFTiler
for tile generation. Enables serving tiles from STAC-cataloged NetCDF files
with curvilinear grids, GLT, or regular grids in projected CRS.
"""
import logging
from typing import Optional
from urllib.parse import urljoin

import aiohttp
import morecantile
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from titiler.multidim.netcdf_router import get_netcdf_tiler

logger = logging.getLogger(__name__)

router = APIRouter()


async def fetch_stac_item(item_url: str) -> dict:
    """
    Fetch a STAC item from a URL.

    Args:
        item_url: URL to the STAC item (JSON)

    Returns:
        STAC item as a dictionary

    Raises:
        HTTPException: if fetch fails or response is not valid JSON
    """
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(item_url, timeout=aiohttp.ClientTimeout(total=10)) as response:
                if response.status != 200:
                    raise HTTPException(
                        status_code=response.status,
                        detail=f"Failed to fetch STAC item from {item_url}: HTTP {response.status}"
                    )
                return await response.json()
    except aiohttp.ClientError as e:
        logger.error(f"Error fetching STAC item from {item_url}: {e}", exc_info=True)
        raise HTTPException(status_code=502, detail=f"Failed to fetch STAC item: {e}")
    except Exception as e:
        logger.error(f"Unexpected error fetching STAC item: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


def resolve_asset_href(item: dict, asset_key: str) -> str:
    """
    Extract and resolve the href for a given asset key from a STAC item.

    Args:
        item: STAC item dictionary
        asset_key: Asset key (e.g., "reflectance", "radiance")

    Returns:
        Absolute URL to the asset

    Raises:
        HTTPException: if asset not found or href missing
    """
    if "assets" not in item:
        raise HTTPException(status_code=400, detail="STAC item has no assets")

    if asset_key not in item["assets"]:
        available = ", ".join(item["assets"].keys())
        raise HTTPException(
            status_code=400,
            detail=f"Asset '{asset_key}' not found. Available assets: {available}"
        )

    asset = item["assets"][asset_key]
    if "href" not in asset:
        raise HTTPException(status_code=400, detail=f"Asset '{asset_key}' has no href")

    href = asset["href"]

    # Resolve relative hrefs against the item's self link
    if not href.startswith(("http://", "https://", "s3://")):
        # Look for self link to use as base
        self_link = next((link["href"] for link in item.get("links", []) if link.get("rel") == "self"), None)
        if self_link:
            href = urljoin(self_link, href)
        else:
            logger.warning(f"Relative href '{href}' found but no self link to resolve against")

    return href


@router.get("/stac-netcdf/info")
async def stac_netcdf_info(
    item_url: str = Query(..., description="URL to the STAC item (JSON)"),
    asset: str = Query(..., description="Asset key containing the NetCDF file"),
):
    """
    Get metadata and bounds for a NetCDF file referenced in a STAC item.

    Args:
        item_url: URL to the STAC item (JSON)
        asset: Asset key (e.g., "reflectance", "data")

    Returns:
        JSON with bounds, variables, grid type, etc. (same as /netcdf/info)
    """
    try:
        # Fetch STAC item
        item = await fetch_stac_item(item_url)

        # Extract NetCDF asset href
        netcdf_url = resolve_asset_href(item, asset)

        logger.info(f"STAC item {item_url} asset '{asset}' -> {netcdf_url}")

        # Delegate to NetCDF tiler
        tiler = get_netcdf_tiler(netcdf_url)

        # Get bounds in WGS84
        if tiler.grid_type == 'curvilinear':
            bounds = tiler.get_bounds()
        elif tiler.grid_type == 'regular':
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
            "stac_item": item_url,
            "asset_key": asset,
            "netcdf_url": netcdf_url,
            "grid_type": tiler.grid_type,
            "crs": tiler.crs if tiler.grid_type == 'regular' else 'EPSG:4326',
            "bounds": bounds,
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

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting STAC-NetCDF info: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stac-netcdf/point")
async def stac_netcdf_point_query(
    item_url: str = Query(..., description="URL to the STAC item (JSON)"),
    asset: str = Query(..., description="Asset key containing the NetCDF file"),
    lon: float = Query(..., description="Longitude in decimal degrees"),
    lat: float = Query(..., description="Latitude in decimal degrees"),
    variable: str = Query(..., description="Variable name to query (e.g., 'reflectance')"),
):
    """
    Query spectral data at a specific lat/lon point from a STAC-referenced NetCDF file.

    Args:
        item_url: URL to the STAC item (JSON)
        asset: Asset key (e.g., "reflectance", "data")
        lon: Longitude in decimal degrees
        lat: Latitude in decimal degrees
        variable: Variable name to query

    Returns:
        JSON with wavelengths, values, units, location, pixel coordinates
    """
    try:
        # Fetch STAC item
        item = await fetch_stac_item(item_url)

        # Extract NetCDF asset href
        netcdf_url = resolve_asset_href(item, asset)

        logger.info(f"STAC point query: {item_url} asset '{asset}' -> {netcdf_url}, lon={lon}, lat={lat}, variable={variable}")

        # Delegate to NetCDF tiler
        tiler = get_netcdf_tiler(netcdf_url)
        result = tiler.query_point(lon, lat, variable)

        # Add STAC context to result
        result["stac_item"] = item_url
        result["asset_key"] = asset

        return result

    except ValueError as e:
        logger.error(f"ValueError in STAC-NetCDF point query: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error querying STAC-NetCDF point: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stac-netcdf/tiles/{tileMatrixSetId}/{z}/{x}/{y}.png")
async def stac_netcdf_tile(
    tileMatrixSetId: str,
    z: int,
    x: int,
    y: int,
    item_url: str = Query(..., description="URL to the STAC item (JSON)"),
    asset: str = Query(..., description="Asset key containing the NetCDF file"),
    variable: str = Query(..., description="Variable name to render"),
    bidx: int = Query(0, description="Band index for 3D variables"),
    rescale_min: Optional[float] = Query(None, description="Minimum value for color scaling"),
    rescale_max: Optional[float] = Query(None, description="Maximum value for color scaling"),
    buffer: int = Query(4, description="Buffer size in pixels to prevent tile seams"),
):
    """
    Generate tiles for a STAC-referenced NetCDF file with curvilinear or regular grids.

    Args:
        tileMatrixSetId: TileMatrixSet ID (e.g., "WebMercatorQuad", "WGS1984Quad")
        z: Zoom level
        x: Tile X coordinate
        y: Tile Y coordinate
        item_url: URL to the STAC item (JSON)
        asset: Asset key (e.g., "reflectance", "data")
        variable: Variable name to render
        bidx: Band index for 3D variables (default: 0)
        rescale_min: Minimum value for color scaling (optional)
        rescale_max: Maximum value for color scaling (optional)
        buffer: Buffer size in pixels (default: 4)
    """
    try:
        # Validate TileMatrixSet
        try:
            tms = morecantile.tms.get(tileMatrixSetId)
        except Exception:
            raise HTTPException(status_code=400, detail=f"Invalid TileMatrixSet: {tileMatrixSetId}")

        # Fetch STAC item
        item = await fetch_stac_item(item_url)

        # Extract NetCDF asset href
        netcdf_url = resolve_asset_href(item, asset)

        logger.info(f"STAC tile: {item_url} asset '{asset}' -> {netcdf_url}, z={z}, x={x}, y={y}, var={variable}")

        # Delegate to NetCDF tiler
        tiler = get_netcdf_tiler(netcdf_url)

        # Auto-detect variable if the requested one doesn't exist
        if variable not in tiler.dataset.variables:
            spatial_vars = []
            for var_name in tiler.dataset.data_vars:
                var = tiler.dataset[var_name]
                if tiler.grid_type == 'regular':
                    if 'x' in var.dims and 'y' in var.dims:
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
        logger.error(f"Error generating STAC-NetCDF tile: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
