"""Custom xarray dataset openers for NetCDF files with EMIT/AVIRIS geolocation.

Provides two openers used by the NetCDF tiler:
- ``curvilinear_aware_opener``: handles NetCDF files with curvilinear grids
  (2D lat/lon geolocation, e.g. EMIT downtrack/crosstrack).
- ``group_aware_opener``: flattens NetCDF group structure and detects CRS from
  ``grid_mapping`` attributes (e.g. AVIRIS regular grids in UTM).
"""
import logging
import os
from urllib.parse import unquote, urlparse

import numpy as np
import xarray as xr

from titiler.xarray import io as titiler_io

logger = logging.getLogger(__name__)


def _get_storage_options(src_path: str) -> dict:
    """
    Build fsspec ``storage_options`` for remote URLs.

    - ``s3://`` URLs use AWS credentials from the environment
      (``AWS_ACCESS_KEY_ID`` / ``AWS_SECRET_ACCESS_KEY`` / ``AWS_SESSION_TOKEN``).
    - ``http(s)://`` URLs use NASA Earthdata authentication when configured:
      an ``EARTHDATA_TOKEN`` bearer token, or a ``~/.netrc`` entry read by
      aiohttp via ``trust_env``. Public HTTPS URLs return ``{}`` so callers keep
      using the async titiler_io opener.

    Returns:
        Dictionary suitable for ``xr.open_dataset(..., storage_options=...)``,
        or an empty dict when no auth applies.
    """
    if not isinstance(src_path, str):
        return {}

    if src_path.startswith('s3://'):
        storage_opts = {}

        if 'AWS_ACCESS_KEY_ID' in os.environ:
            storage_opts['key'] = os.environ['AWS_ACCESS_KEY_ID']

        if 'AWS_SECRET_ACCESS_KEY' in os.environ:
            storage_opts['secret'] = os.environ['AWS_SECRET_ACCESS_KEY']

        if 'AWS_SESSION_TOKEN' in os.environ:
            storage_opts['token'] = os.environ['AWS_SESSION_TOKEN']

        if storage_opts:
            logger.info(f"Configured S3 storage_options for {src_path} (key: {'set' if 'key' in storage_opts else 'not set'})")
            return storage_opts
        else:
            logger.warning(f"S3 URL detected but no AWS credentials found in environment: {src_path}")
        return {}

    if src_path.startswith(('http://', 'https://')):
        return _get_earthdata_https_options(src_path)

    return {}


def _get_earthdata_https_options(src_path: str) -> dict:
    """
    Build fsspec HTTPFileSystem ``storage_options`` for NASA Earthdata HTTPS URLs.

    Two mechanisms, checked in order:

    1. ``EARTHDATA_TOKEN`` — an Earthdata Login (EDL) bearer token, sent as an
       ``Authorization: Bearer <token>`` header on every request (and preserved
       across the URS OAuth redirect since fsspec keeps one client session).
    2. ``~/.netrc`` — a ``machine urs.earthdata.nasa.gov`` entry. aiohttp reads
       it automatically when ``trust_env=True`` and re-applies the credentials
       to the redirect host. Enabled by default unless ``EARTHDATA_USE_NETRC``
       is set to a falsey value.

    Local/rewritten paths never reach here (they are resolved to filesystem
    paths before this is called), so this only affects genuinely remote URLs.
    """
    token = os.environ.get('EARTHDATA_TOKEN')
    if token:
        logger.info(f"Configured Earthdata bearer-token auth for {src_path}")
        return {'client_kwargs': {'headers': {'Authorization': f'Bearer {token}'}}}

    use_netrc = os.environ.get('EARTHDATA_USE_NETRC', 'true').lower() not in ('0', 'false', 'no', '')
    netrc_path = os.path.join(os.path.expanduser('~'), '.netrc')
    if use_netrc and os.path.exists(netrc_path):
        logger.info(f"Configured Earthdata .netrc auth (trust_env) for {src_path}")
        return {'client_kwargs': {'trust_env': True}}

    logger.debug(f"HTTPS URL with no Earthdata auth configured, using default opener: {src_path}")
    return {}


def curvilinear_aware_opener(src_path: str, *args, **kwargs):
    """Custom opener that handles NetCDF files with curvilinear grids (2D lat/lon geolocation)"""
    logger.info(f"curvilinear_aware_opener called with: {src_path}")

    # Build storage_options for remote URLs (S3 creds or Earthdata HTTPS auth)
    storage_options = _get_storage_options(src_path)

    # When auth is needed, call xr.open_dataset directly
    # (titiler_io's AioSession opener doesn't accept storage_options)
    if storage_options:
        logger.info("Opening authenticated remote dataset with xr.open_dataset (bypassing titiler_io)")
        dataset = xr.open_dataset(src_path, engine='h5netcdf', storage_options=storage_options)
    else:
        # Call the original titiler function for local / public URLs
        dataset = titiler_io.xarray_open_dataset(src_path, *args, **kwargs)

    # Check if this is a curvilinear grid file
    is_curvilinear = ('downtrack' in dataset.dims and 'crosstrack' in dataset.dims)

    if is_curvilinear:
        logger.info(f"Detected NetCDF with curvilinear grid (downtrack/crosstrack dimensions)")

        # Convert URL to filepath if needed
        filepath = src_path
        if isinstance(src_path, str):
            if src_path.startswith('http://localhost') or src_path.startswith('http://127.0.0.1'):
                parsed = urlparse(src_path)
                url_path = unquote(parsed.path)
                if url_path.startswith('/Missions'):
                    cwd = os.getcwd()
                    mmgis_root = os.path.abspath(os.path.join(cwd, '..', '..'))
                    filepath = os.path.join(mmgis_root, url_path.lstrip('/'))

        try:
            logger.info(f"Opening location group from: {filepath}")
            # Use same storage_options for group opening
            location_storage_options = _get_storage_options(filepath)
            location_ds = xr.open_dataset(
                filepath,
                group='location',
                engine='h5netcdf',
                storage_options=location_storage_options if location_storage_options else None
            )

            if 'lat' in location_ds.variables and 'lon' in location_ds.variables:
                logger.info("Applying curvilinear grid geolocation preprocessing")

                lat = location_ds['lat'].values
                lon = location_ds['lon'].values

                # Rename dimensions to y/x first
                dataset = dataset.rename({'downtrack': 'y', 'crosstrack': 'x'})

                # Compute bounds from actual lat/lon data
                min_lat, max_lat = float(np.nanmin(lat)), float(np.nanmax(lat))
                min_lon, max_lon = float(np.nanmin(lon)), float(np.nanmax(lon))

                # Create coordinate arrays that span the geographic extent
                # This maps pixel space to geographic space
                y_coords = np.linspace(max_lat, min_lat, dataset.sizes['y'])  # latitude decreases with y
                x_coords = np.linspace(min_lon, max_lon, dataset.sizes['x'])  # longitude increases with x

                # Add 1D coordinate arrays for y and x dimensions (geographic coordinates)
                dataset = dataset.assign_coords({
                    'y': y_coords,
                    'x': x_coords,
                    'latitude': (['y', 'x'], lat),
                    'longitude': (['y', 'x'], lon)
                })

                # Add CF metadata
                dataset['y'].attrs.update({
                    'standard_name': 'projection_y_coordinate',
                    'long_name': 'y coordinate of projection',
                    'units': 'degrees_north',
                    'axis': 'Y'
                })
                dataset['x'].attrs.update({
                    'standard_name': 'projection_x_coordinate',
                    'long_name': 'x coordinate of projection',
                    'units': 'degrees_east',
                    'axis': 'X'
                })
                dataset['latitude'].attrs.update({
                    'standard_name': 'latitude',
                    'long_name': 'latitude',
                    'units': 'degrees_north'
                })
                dataset['longitude'].attrs.update({
                    'standard_name': 'longitude',
                    'long_name': 'longitude',
                    'units': 'degrees_east'
                })

                # Write CRS
                dataset.rio.write_crs("EPSG:4326", inplace=True)

                logger.info(f"Curvilinear grid preprocessing complete - bounds: ({min_lon}, {min_lat}, {max_lon}, {max_lat})")

            location_ds.close()

        except Exception as e:
            logger.warning(f"Could not apply curvilinear grid preprocessing: {e}", exc_info=True)

    return dataset


def group_aware_opener(src_path: str, *args, **kwargs):
    """
    Custom opener that flattens NetCDF group structure
    Makes variables from all groups accessible at root level
    """
    logger.info(f"group_aware_opener called with: {src_path}")

    # Build storage_options for remote URLs (S3 creds or Earthdata HTTPS auth)
    storage_options = _get_storage_options(src_path)

    # Convert URL to filepath if needed
    filepath = src_path
    if isinstance(src_path, str):
        if src_path.startswith('http://localhost') or src_path.startswith('http://127.0.0.1'):
            parsed = urlparse(src_path)
            url_path = unquote(parsed.path)
            if url_path.startswith('/Missions'):
                cwd = os.getcwd()
                mmgis_root = os.path.abspath(os.path.join(cwd, '..', '..'))
                filepath = os.path.join(mmgis_root, url_path.lstrip('/'))

    # Open root dataset first
    # When auth is needed, call xr.open_dataset directly
    # (titiler_io's AioSession opener doesn't accept storage_options)
    if storage_options:
        logger.info("Opening authenticated remote dataset with xr.open_dataset (bypassing titiler_io)")
        dataset = xr.open_dataset(src_path, engine='h5netcdf', storage_options=storage_options)
    else:
        dataset = titiler_io.xarray_open_dataset(src_path, *args, **kwargs)

    # Option 1: Identify root CRS variable before flattening groups
    # This preserves the grid_mapping reference for grouped variables
    root_crs_var = None
    root_crs_var_name = None
    for var_name in dataset.data_vars:
        if 'grid_mapping_name' in dataset[var_name].attrs:
            root_crs_var = dataset[var_name]
            root_crs_var_name = var_name
            logger.info(f"Found root CRS variable: {var_name} (grid_mapping_name={root_crs_var.attrs['grid_mapping_name']})")
            break

    # Try to flatten groups if this is an HDF5/NetCDF4 file
    try:
        # Note: h5py can't open remote URLs (s3:// or http(s)://), skip group
        # scan for those — remote datasets are opened via xarray/fsspec instead.
        if filepath.startswith(('s3://', 'http://', 'https://')):
            logger.info("Skipping group flattening for remote URL (h5py limitation)")
        else:
            import h5py

            with h5py.File(filepath, 'r') as f:
                logger.info(f"Scanning for groups in: {filepath}")

                # Find all groups with datasets
                for group_name in f.keys():
                    if isinstance(f[group_name], h5py.Group):
                        logger.info(f"Found group: {group_name}")

                        try:
                            # Open this group as an xarray dataset
                            # Use same storage_options as root dataset
                            group_storage_options = _get_storage_options(filepath)
                            group_ds = xr.open_dataset(
                                filepath,
                                group=group_name,
                                engine='h5netcdf',
                                storage_options=group_storage_options if group_storage_options else None
                            )

                            # Add variables from this group to the main dataset
                            for var_name in group_ds.data_vars:
                                var_data = group_ds[var_name]

                                # Check if variable has dimensions that match root coordinates
                                # and assign coordinates from root dataset if available
                                new_coords = {}
                                for dim in var_data.dims:
                                    if dim in dataset.coords:
                                        new_coords[dim] = dataset.coords[dim]
                                    elif dim in group_ds.coords:
                                        new_coords[dim] = group_ds.coords[dim]

                                # Preserve original attributes including grid_mapping
                                preserved_attrs = var_data.attrs.copy()

                                # Option 1: If variable has grid_mapping attribute, verify CRS variable exists
                                if 'grid_mapping' in preserved_attrs:
                                    grid_mapping_ref = preserved_attrs['grid_mapping']
                                    logger.info(f"Variable {group_name}/{var_name} references grid_mapping: {grid_mapping_ref}")

                                    # Ensure the referenced CRS variable is available in root dataset
                                    if grid_mapping_ref not in dataset.data_vars and root_crs_var_name:
                                        logger.info(f"CRS variable '{grid_mapping_ref}' not in dataset, but found '{root_crs_var_name}'")

                                # Update coordinates if needed (without forcing data load)
                                if new_coords:
                                    # Assign new coordinates without calling .values (lazy loading)
                                    var_data = var_data.assign_coords(new_coords)

                                # Update attributes
                                var_data.attrs.update(preserved_attrs)

                                # Use group_name/var_name format if collision
                                if var_name in dataset.data_vars:
                                    new_name = f"{group_name}_{var_name}"
                                    logger.info(f"Variable collision: renaming {group_name}/{var_name} to {new_name}")
                                    dataset[new_name] = var_data
                                else:
                                    logger.info(f"Adding variable from group: {group_name}/{var_name} with dims {var_data.dims}")
                                    dataset[var_name] = var_data

                            group_ds.close()
                        except Exception as e:
                            logger.warning(f"Could not open group {group_name}: {e}")
    except Exception as e:
        logger.info(f"Group flattening not applied (may not be HDF5/NetCDF4): {e}")

    # Rename dimensions to standard names (y/x) if needed
    try:
        rename_map = {}
        if 'northing' in dataset.dims:
            rename_map['northing'] = 'y'
        if 'easting' in dataset.dims:
            rename_map['easting'] = 'x'

        if rename_map:
            logger.info(f"Renaming dimensions: {rename_map}")
            dataset = dataset.rename(rename_map)

    except Exception as e:
        logger.warning(f"Could not rename dimensions: {e}")

    # Apply CRS information if dataset has x/y coordinates
    try:
        # Check for various coordinate name patterns
        x_coord = None
        y_coord = None

        if 'x' in dataset.coords and 'y' in dataset.coords:
            x_coord, y_coord = 'x', 'y'

        if x_coord and y_coord:
            # Look for CRS variable (like transverse_mercator)
            crs_var = None
            for var_name in dataset.data_vars:
                if 'grid_mapping_name' in dataset[var_name].attrs or 'crs' in var_name.lower():
                    crs_var = var_name
                    break

            # Set CRS using rioxarray
            if crs_var:
                # Try to get WKT string from crs_wkt or spatial_ref attribute
                wkt = dataset[crs_var].attrs.get('crs_wkt') or dataset[crs_var].attrs.get('spatial_ref')

                if wkt:
                    # Decode bytes to string if needed
                    if isinstance(wkt, bytes):
                        wkt = wkt.decode('utf-8')

                    logger.info(f"Setting CRS from WKT: {wkt[:100]}...")

                    # Option 2: Detect UTM zones and convert to explicit EPSG codes
                    import re
                    utm_match = re.search(r'UTM zone (\d+)([NS])', wkt)
                    if utm_match:
                        zone = int(utm_match.group(1))
                        hemisphere = utm_match.group(2)
                        # EPSG codes: 32601-32660 for UTM North, 32701-32760 for UTM South
                        epsg_code = (32600 + zone) if hemisphere == 'N' else (32700 + zone)
                        logger.info(f"Detected UTM Zone {zone}{hemisphere} → EPSG:{epsg_code}")
                        dataset.rio.write_crs(f"EPSG:{epsg_code}", inplace=True)
                    else:
                        # Not UTM or couldn't parse - use WKT directly
                        dataset.rio.write_crs(wkt, inplace=True)

                    # Parse and set GeoTransform if available
                    geotransform_str = dataset[crs_var].attrs.get('GeoTransform')
                    if geotransform_str:
                        if isinstance(geotransform_str, bytes):
                            geotransform_str = geotransform_str.decode('utf-8')

                        # Parse GeoTransform: [x_origin, pixel_width, x_rotation, y_origin, y_rotation, pixel_height]
                        parts = [float(x) for x in geotransform_str.split()]

                        # Import Affine for transform
                        from affine import Affine
                        transform = Affine(parts[1], parts[2], parts[0], parts[4], parts[5], parts[3])

                        logger.info(f"Setting transform from GeoTransform: {transform}")
                        dataset.rio.write_transform(transform, inplace=True)

                    # Set spatial dimensions after CRS and transform
                    dataset = dataset.rio.set_spatial_dims(x_dim=x_coord, y_dim=y_coord)

                    # Validation logging
                    bounds = dataset.rio.bounds()
                    logger.info(f"✓ CRS configured successfully:")
                    logger.info(f"  CRS: {dataset.rio.crs}")
                    logger.info(f"  Bounds: {bounds}")
                    logger.info(f"  Transform: {dataset.rio.transform()}")
                    logger.info(f"  Shape: {dataset.rio.shape}")
                else:
                    logger.warning(f"CRS variable {crs_var} found but no WKT string available")
                    # Fall back to assuming WGS84
                    dataset.rio.write_crs("EPSG:4326", inplace=True)
                    dataset = dataset.rio.set_spatial_dims(x_dim=x_coord, y_dim=y_coord)
            else:
                # No CRS variable found, assume lat/lon
                logger.info("No CRS variable found, assuming EPSG:4326 (WGS84)")
                dataset.rio.write_crs("EPSG:4326", inplace=True)
                dataset = dataset.rio.set_spatial_dims(x_dim=x_coord, y_dim=y_coord)

    except Exception as e:
        logger.warning(f"Could not set CRS information: {e}", exc_info=True)

    logger.info(f"Final dataset variables: {list(dataset.data_vars.keys())}")
    return dataset
