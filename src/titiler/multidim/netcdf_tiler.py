"""
Tiler for NetCDF files with curvilinear or regular grids
Handles curvilinear grids with 2D lat/lon geolocation arrays
and regular grids with 1D coordinate arrays in projected CRS
"""
import json
import logging
import os
import time
from io import BytesIO
from typing import Optional, Tuple

import morecantile
import numpy as np
import rasterio
import xarray as xr
from affine import Affine
from morecantile import Tile
from PIL import Image
from pyproj import Transformer
from rasterio.warp import reproject, Resampling
from scipy.interpolate import griddata
from scipy.ndimage import zoom

logger = logging.getLogger(__name__)


def _get_storage_options(filepath: str) -> Optional[dict]:
    """
    Build fsspec ``storage_options`` for remote URLs.

    Delegates to :func:`titiler.multidim.netcdf_openers._get_storage_options`
    so the S3-credential and NASA Earthdata HTTPS auth logic lives in one place.
    Returns ``None`` (rather than an empty dict) when no auth applies, matching
    the ``xr.open_dataset(storage_options=None)`` convention used below.
    """
    from titiler.multidim.netcdf_openers import _get_storage_options as _opts
    opts = _opts(filepath)
    return opts or None


# A signed archive URL is treated as stale this long before it actually expires.
SIGNED_URL_MARGIN_SECONDS = 600
# Used when a redirect carries no readable expiry.
SIGNED_URL_FALLBACK_SECONDS = 600


def _signed_url_expiry(url: str, now: float) -> float:
    """Epoch seconds at which a redirect URL stops working (CloudFront ``Expires``
    or S3 ``X-Amz-Date`` + ``X-Amz-Expires``); a short fallback if neither is present."""
    from datetime import datetime, timezone
    from urllib.parse import parse_qs, urlparse

    q = parse_qs(urlparse(url).query)
    try:
        if 'Expires' in q:
            return float(q['Expires'][0])
        if 'X-Amz-Expires' in q and 'X-Amz-Date' in q:
            start = datetime.strptime(q['X-Amz-Date'][0], '%Y%m%dT%H%M%SZ').replace(tzinfo=timezone.utc)
            return start.timestamp() + float(q['X-Amz-Expires'][0])
    except (ValueError, IndexError):
        pass
    return now + SIGNED_URL_FALLBACK_SECONDS


def _resolve_signed_url(url: str, storage_options: Optional[dict]) -> Optional[Tuple[str, float]]:
    """
    NASA's archive answers every request with a redirect to a short-lived signed
    URL (CloudFront). Following it per chunk costs ~0.5 s of the ~0.65 s a chunk
    read takes, so resolve it once and read chunks from the signed URL directly.

    Returns (signed_url, expires_at_epoch), or None if the URL does not redirect
    (not an archive that signs) or the request fails - callers then read the
    original URL as before. The bearer token is sent only to ``url``, never to
    the redirect target.
    """
    import requests

    headers = {'Range': 'bytes=0-0'}
    headers.update(((storage_options or {}).get('client_kwargs') or {}).get('headers') or {})
    try:
        r = requests.get(url, headers=headers, allow_redirects=False, timeout=30)
    except Exception as e:
        logger.debug(f"Could not resolve a signed URL for {url}: {e}")
        return None
    location = r.headers.get('location')
    if r.status_code not in (301, 302, 303, 307, 308) or not location:
        return None
    if not location.startswith('https://'):
        return None
    return location, _signed_url_expiry(location, time.time())


EDL_HOST = 'urs.earthdata.nasa.gov'


def _earthdata_auth_failure(url: str, storage_options: Optional[dict]) -> Optional[Exception]:
    """
    Why a failed open of an https file was an Earthdata login problem, or None.

    NASA's archive answers a request it does not accept with a redirect to
    ``urs.earthdata.nasa.gov``, and the client then ends up on an HTML login page,
    so a bad token only shows later as a file-format error. This re-asks once,
    without following the redirect, and says what is wrong:

    - a bearer token was sent and EDL still redirected to login: it was rejected
      (``LoginAttemptFailure``);
    - no token and no ~/.netrc were configured: say so (``LoginStrategyUnavailable``).

    A ~/.netrc setup is left alone: requests would not follow the redirect that
    lets netrc log in, so a redirect here would not prove anything. Called only
    after a failed open, so a healthy request costs nothing. The exceptions carry
    fixed text; the upstream response is never put in them.
    """
    if not url.startswith(('http://', 'https://')):
        return None
    from earthaccess_auth.exceptions import LoginAttemptFailure, LoginStrategyUnavailable
    import requests

    client_kwargs = (storage_options or {}).get('client_kwargs') or {}
    headers = dict(client_kwargs.get('headers') or {})
    has_token = bool(headers.get('Authorization'))
    if not has_token and client_kwargs.get('trust_env'):
        return None
    headers['Range'] = 'bytes=0-0'
    try:
        r = requests.get(url, headers=headers, allow_redirects=False, timeout=30)
    except Exception as e:
        logger.debug(f"Could not check Earthdata access for {url}: {e}")
        return None
    location = r.headers.get('location') or ''
    if r.status_code not in (301, 302, 303, 307, 308) or EDL_HOST not in location:
        return None
    if has_token:
        return LoginAttemptFailure(
            'Earthdata Login did not accept EARTHDATA_TOKEN (expired or invalid)'
        )
    return LoginStrategyUnavailable(
        'This file needs NASA Earthdata Login: set EARTHDATA_TOKEN, or add a '
        f'{EDL_HOST} entry to ~/.netrc, in the tile server environment'
    )


class NetCDFTiler:
    """Tile generator for NetCDF files with curvilinear grids (2D lat/lon) or regular grids (1D projected coordinates)"""

    def __init__(self, filepath: str):
        """
        Initialize tiler - auto-detects curvilinear or regular grid

        Args:
            filepath: Path to NetCDF file
        """
        self.filepath = filepath
        self.dataset = None
        self.grid_type = None  # 'curvilinear' or 'regular'
        self.data_ranges = {}  # Cache of min/max values per variable
        self.nodata_values = {}  # Cache of _FillValue per variable
        self._variable_cache = {}  # Cache of loaded variable DataArrays for faster access

        # Grid-specific attributes
        self.lat = None  # For curvilinear grids (2D lat/lon)
        self.lon = None  # For curvilinear grids (2D lat/lon)
        self.easting = None  # For regular grids (1D coordinates in projected CRS)
        self.northing = None  # For regular grids (1D coordinates in projected CRS)
        self.crs = None  # For regular grids (e.g., 'EPSG:32611')

        # GLT attributes (curvilinear grids only)
        self.glt_x = None
        self.glt_y = None
        self.has_glt = False
        self.glt_transform = None  # Affine transform for GLT grid
        self.glt_crs = None  # CRS for GLT grid (typically WGS84)

        # Elevation data (curvilinear grids only)
        self.elev = None

        # Spectral metadata
        self.wavelengths = None
        self.fwhm = None  # Full-width half-maximum
        self.good_wavelengths = None  # 1 = usable band, 0 = water-absorption / flagged band
        self.band_names = None

        # Performance optimizations
        self._transformer = None  # Cached pyproj Transformer for regular grids
        self._kerchunk_group = None  # zarr group opened via a kerchunk reference sidecar, if found
        self.expires_at = None  # epoch seconds after which chunk reads stop working (signed URL), or None

        try:
            self._load_dataset()
        except Exception as e:
            failure = _earthdata_auth_failure(filepath, _get_storage_options(filepath))
            if failure is not None:
                raise failure from e
            raise

    def _load_dataset(self):
        """Load dataset and detect grid type (curvilinear vs regular)"""
        logger.info(f"Loading dataset: {self.filepath}")

        # Get storage options if needed (S3 creds or Earthdata HTTPS auth)
        storage_options = _get_storage_options(self.filepath)

        # Remote files that ship a kerchunk sidecar (EMIT L3) are opened from it:
        # the sidecar already holds the metadata and every chunk's byte range, so
        # none of h5netcdf's sequential HDF5 header reads over the network happen.
        if self._try_open_from_sidecar(storage_options):
            return

        # First, try to detect if this has a location group with 2D lat/lon (curvilinear grid)
        is_curvilinear = False
        location_ds = None

        try:
            # Try to open location group
            location_ds = xr.open_dataset(
                self.filepath,
                group='location',
                engine='h5netcdf',
                storage_options=storage_options
            )
            if 'lat' in location_ds.variables and 'lon' in location_ds.variables:
                is_curvilinear = True
                logger.info("Found location data in 'location' group")
        except Exception:
            # Fallback: Check if lat/lon exist in root dataset
            try:
                root_ds = xr.open_dataset(
                    self.filepath,
                    engine='h5netcdf',
                    storage_options=storage_options
                )
                if 'lat' in root_ds.variables and 'lon' in root_ds.variables:
                    if len(root_ds['lat'].dims) == 2:
                        # 2D lat/lon -> per-pixel geolocation (curvilinear)
                        is_curvilinear = True
                        location_ds = root_ds
                        logger.info("Found location data in root group")
                    elif len(root_ds['lat'].dims) == 1 and len(root_ds['lon'].dims) == 1:
                        # 1D lat/lon coordinates -> already-gridded regular
                        # lat/lon product (e.g. EMIT L3 mosaics). No GLT or
                        # curvilinear reprojection needed - just reproject
                        # this existing grid to the tile CRS.
                        self.dataset = root_ds
                        self.grid_type = 'regular_latlon'
                        self.crs = 'EPSG:4326'
                        self.lat = root_ds['lat'].values
                        self.lon = root_ds['lon'].values
                        logger.info("✓ Detected regular lat/lon grid (already gridded)")
                        logger.info(f"  Lat range: {self.lat.min():.4f} to {self.lat.max():.4f} ({len(self.lat)} points)")
                        logger.info(f"  Lon range: {self.lon.min():.4f} to {self.lon.max():.4f} ({len(self.lon)} points)")
                        self._try_load_kerchunk_sidecar(storage_options)
                if not is_curvilinear and self.grid_type is None and root_ds is not None:
                    root_ds.close()
            except Exception as e:
                logger.debug(f"Could not check root for location data: {e}")

        if is_curvilinear and location_ds is not None:
            # Curvilinear grid - load root dataset if not already loaded
            if self.dataset is None:
                # Need to load root dataset separately
                self.dataset = xr.open_dataset(
                    self.filepath,
                    engine='h5netcdf',
                    storage_options=storage_options
                )

            self.grid_type = 'curvilinear'

            # Extract lat/lon arrays
            self.lat = location_ds['lat'].values
            self.lon = location_ds['lon'].values

            # Check for pre-computed Ground Lookup Table (GLT)
            if 'glt_x' in location_ds.variables and 'glt_y' in location_ds.variables:
                self.glt_x = location_ds['glt_x'].values
                self.glt_y = location_ds['glt_y'].values

                # Extract GLT geotransform and projection from root dataset
                if 'geotransform' in self.dataset.attrs and 'spatial_ref' in self.dataset.attrs:
                    from affine import Affine
                    gt = self.dataset.attrs['geotransform']
                    # GDAL geotransform: [x_origin, pixel_width, rotation, y_origin, rotation, pixel_height]
                    self.glt_transform = Affine(gt[1], gt[2], gt[0], gt[4], gt[5], gt[3])
                    self.glt_crs = self.dataset.attrs['spatial_ref']
                    self.has_glt = True
                    logger.info(f"✓ Found GLT with geotransform - will use fast array indexing")
                    logger.info(f"  GLT shape: {self.glt_x.shape}")
                    logger.info(f"  GLT CRS: {self.glt_crs[:50]}...")
                    logger.info(f"  GLT transform: {self.glt_transform}")
                else:
                    logger.warning("GLT found but missing geotransform/spatial_ref - falling back to interpolation")
                    self.glt_x = None
                    self.glt_y = None
                    self.has_glt = False
            else:
                self.glt_x = None
                self.glt_y = None
                self.has_glt = False
                logger.info("No GLT found - will use interpolation")

            # Extract elevation if available
            if 'elev' in location_ds.variables:
                self.elev = location_ds['elev'].values
                logger.info(f"✓ Extracted elevation data")
            else:
                self.elev = None

            location_ds.close()

            logger.info(f"✓ Detected curvilinear grid (2D lat/lon geolocation)")
            logger.info(f"  Dataset shape: {self.dataset.dims}")
            logger.info(f"  Lat range: {np.nanmin(self.lat):.4f} to {np.nanmax(self.lat):.4f}")
            logger.info(f"  Lon range: {np.nanmin(self.lon):.4f} to {np.nanmax(self.lon):.4f}")
        elif self.grid_type == 'regular_latlon':
            # Already fully set up above (1D lat/lon coords found in root dataset)
            pass
        else:
            # Possibly regular grid - use group_aware_opener to get CRS and flatten groups
            from titiler.multidim.netcdf_openers import group_aware_opener

            logger.info("No location group found, trying group_aware_opener for regular grid...")
            self.dataset = group_aware_opener(self.filepath)

            # Check for regular grid (projected coordinates)
            # After group_aware_opener, dimensions are renamed to x/y
            if 'x' in self.dataset.coords and 'y' in self.dataset.coords:
                self.grid_type = 'regular'
                self.easting = self.dataset['x'].values
                self.northing = self.dataset['y'].values

                # Get CRS from rioxarray (set by group_aware_opener)
                if hasattr(self.dataset, 'rio') and self.dataset.rio.crs:
                    self.crs = str(self.dataset.rio.crs)
                    logger.info(f"✓ Detected regular grid (1D projected coordinates)")
                    logger.info(f"  CRS: {self.crs}")
                    logger.info(f"  Easting range: {self.easting.min():.1f} to {self.easting.max():.1f} m")
                    logger.info(f"  Northing range: {self.northing.min():.1f} to {self.northing.max():.1f} m")
                    logger.info(f"  Grid size: {len(self.easting)} x {len(self.northing)}")
                else:
                    raise ValueError("Regular grid file missing CRS information after group_aware_opener")
            else:
                raise ValueError("Could not detect grid type (neither curvilinear nor regular grid structure found)")

        # Try to extract wavelength metadata (works for both grid types)
        try:
            is_remote = self.filepath.startswith(('s3://', 'http://', 'https://'))

            if is_remote:
                # h5py can't probe remote files for group existence; open the
                # EMIT/AVIRIS 'sensor_band_parameters' group directly via xarray
                # (fsspec handles the S3 creds / Earthdata auth in storage_options).
                try:
                    params = xr.open_dataset(
                        self.filepath,
                        group='sensor_band_parameters',
                        engine='h5netcdf',
                        storage_options=storage_options
                    )
                    self._extract_band_params(params)
                    params.close()
                except Exception as e:
                    logger.debug(f"No sensor_band_parameters group on remote file: {e}")
            else:
                import h5py
                with h5py.File(self.filepath, 'r') as f:
                    if 'sensor_band_parameters' in f.keys():
                        params = xr.open_dataset(
                            self.filepath,
                            group='sensor_band_parameters',
                            engine='h5netcdf',
                            storage_options=storage_options
                        )
                        self._extract_band_params(params)
                        params.close()
        except Exception as e:
            logger.debug(f"Could not extract wavelength metadata: {e}")

    def _extract_band_params(self, params):
        """Pull wavelength/FWHM arrays from an opened sensor_band_parameters group."""
        if 'wavelengths' in params.variables:
            self.wavelengths = params['wavelengths'].values
            logger.info(f"✓ Extracted {len(self.wavelengths)} wavelengths")
        if 'fwhm' in params.variables:
            self.fwhm = params['fwhm'].values
            logger.info(f"✓ Extracted FWHM data")
        if 'good_wavelengths' in params.variables:
            self.good_wavelengths = params['good_wavelengths'].values

    def _sidecar_mapper(self, storage_options: dict):
        """
        A zarr-compatible mapper over the kerchunk reference sidecar
        ("<file>.sidecar.json", e.g. shipped next to EMIT L3 products), or None
        if the file has no sidecar or it cannot be read.
        """
        if not self.filepath.endswith('.nc'):
            return None

        sidecar_url = self.filepath[:-len('.nc')] + '.sidecar.json'

        try:
            import fsspec
            with fsspec.open(sidecar_url, **(storage_options or {})) as f:
                refs = json.load(f)
        except Exception as e:
            logger.debug(f"No kerchunk sidecar at {sidecar_url}: {e}")
            return None

        try:
            base_dir = self.filepath.rsplit('/', 1)[0]
            remote_protocol = 'https' if self.filepath.startswith(('http://', 'https://')) else 's3'
            remote_options = dict(storage_options or {})

            if remote_protocol == 'https':
                signed = _resolve_signed_url(self.filepath, storage_options)
                if signed is not None:
                    signed_url, self.expires_at = signed
                    name = self.filepath.rsplit('/', 1)[1]
                    point_at = '{{u}}/' + name
                    swapped = 0
                    for ref in refs.get('refs', {}).values():
                        if isinstance(ref, list) and ref and ref[0] == point_at:
                            ref[0] = signed_url
                            swapped += 1
                    if swapped:
                        # The signed URL needs no credentials; do not send the
                        # bearer token on to the CDN.
                        remote_options.pop('client_kwargs', None)
                        logger.info(f"Reading chunks from a signed URL (valid ~{int(self.expires_at - time.time())} s)")
                    else:
                        self.expires_at = None

            remote_options['asynchronous'] = True

            fs = fsspec.filesystem(
                'reference',
                fo=refs,
                remote_protocol=remote_protocol,
                remote_options=remote_options,
                # Sidecar refs are generated against the original NASA URL;
                # repoint them at wherever this copy actually lives.
                template_overrides={'u': base_dir},
                asynchronous=True,
            )
            return fs.get_mapper('')
        except Exception as e:
            logger.warning(f"Found kerchunk sidecar {sidecar_url} but could not build a reference filesystem: {e}")
            return None

    def _try_open_from_sidecar(self, storage_options: dict) -> bool:
        """
        Open a remote regular lat/lon product from its kerchunk sidecar instead
        of through h5netcdf. Sets up the same state the h5netcdf path does
        (dataset, lat/lon, grid type, wavelengths) and returns True; returns
        False, leaving the tiler untouched, for anything it does not handle so
        the normal path runs.

        Over NASA https each HDF5 header read is a separate ~2 s round trip, so
        h5netcdf took ~13 s to open one L3 scene; the sidecar path takes ~3 s
        (one fetch of the sidecar, one read of lat/lon). Tile data is read the
        same way afterwards: one chunk per ranged request, in parallel.
        """
        if not self.filepath.startswith(('s3://', 'http://', 'https://')):
            return False

        mapper = self._sidecar_mapper(storage_options)
        if mapper is None:
            return False

        try:
            import zarr

            ds = xr.open_dataset(mapper, engine='zarr', consolidated=False, chunks=None)
            lat_ok = 'lat' in ds.variables and ds['lat'].ndim == 1
            lon_ok = 'lon' in ds.variables and ds['lon'].ndim == 1
            if not (lat_ok and lon_ok):
                ds.close()
                logger.debug("Sidecar dataset does not have 1D lat/lon; using the normal open path")
                return False

            self.dataset = ds
            self.grid_type = 'regular_latlon'
            self.crs = 'EPSG:4326'
            self.lat = ds['lat'].values
            self.lon = ds['lon'].values
            self._kerchunk_group = zarr.open(mapper, mode='r')

            # zarr arrays read straight from the group (xr's group= is not
            # accepted together with a mapper)
            try:
                params = self._kerchunk_group['sensor_band_parameters']
                if 'wavelengths' in params:
                    self.wavelengths = params['wavelengths'][:]
                    logger.info(f"✓ Extracted {len(self.wavelengths)} wavelengths")
                if 'fwhm' in params:
                    self.fwhm = params['fwhm'][:]
                if 'good_wavelengths' in params:
                    self.good_wavelengths = params['good_wavelengths'][:]
            except Exception as e:
                logger.debug(f"No sensor_band_parameters in sidecar: {e}")

            logger.info("✓ Opened from kerchunk sidecar (regular lat/lon grid)")
            logger.info(f"  Lat range: {self.lat.min():.4f} to {self.lat.max():.4f} ({len(self.lat)} points)")
            logger.info(f"  Lon range: {self.lon.min():.4f} to {self.lon.max():.4f} ({len(self.lon)} points)")
            return True
        except Exception as e:
            logger.warning(f"Could not open {self.filepath} from its sidecar, using the normal path: {e}")
            if self.dataset is not None:
                try:
                    self.dataset.close()
                except Exception:
                    pass
            self.dataset = None
            self.grid_type = None
            self.crs = None
            self.lat = None
            self.lon = None
            self._kerchunk_group = None
            return False

    def _try_load_kerchunk_sidecar(self, storage_options: dict):
        """
        Open the kerchunk reference sidecar for query_point's fast path, for
        files opened through h5netcdf (see _try_open_from_sidecar for files
        opened from the sidecar directly).

        Lets query_point fetch a pixel's chunks concurrently instead of h5py's
        sequential per-chunk iteration - ~2s vs ~40s for a full-spectrum read
        on a small-band-chunk file.

        No-ops (self._kerchunk_group stays None) if no sidecar exists or it
        fails to open; callers fall back to the normal xarray read path.
        """
        mapper = self._sidecar_mapper(storage_options)
        if mapper is None:
            return
        try:
            import zarr
            self._kerchunk_group = zarr.open(mapper, mode='r')
            logger.info(f"✓ Loaded kerchunk sidecar for fast point queries: {self.filepath}")
        except Exception as e:
            logger.warning(f"Found kerchunk sidecar but failed to open via zarr: {e}")
            self._kerchunk_group = None

    def resolve_rgb_bands(self, rgb_nm) -> list:
        """
        The band index nearest to each target wavelength (nm), skipping bands the
        file flags as bad (``good_wavelengths == 0``) - the rule the
        emit-data-streamer uses for its true-colour default.
        """
        if self.wavelengths is None or len(self.wavelengths) == 0:
            raise ValueError("This file has no band wavelengths, so RGB bands cannot be chosen by wavelength")
        wl = np.asarray(self.wavelengths, dtype=float)
        usable = np.isfinite(wl) & (wl != -9999)
        if self.good_wavelengths is not None and len(self.good_wavelengths) == len(wl):
            usable &= np.asarray(self.good_wavelengths).astype(bool)
        if not usable.any():
            raise ValueError("This file has no usable bands")
        candidates = np.flatnonzero(usable)
        return [int(candidates[np.argmin(np.abs(wl[candidates] - float(nm)))]) for nm in rgb_nm]

    def is_stale(self) -> bool:
        """True once the signed URL chunk reads depend on is about to expire."""
        return self.expires_at is not None and time.time() > self.expires_at - SIGNED_URL_MARGIN_SECONDS

    def get_bounds(self) -> Tuple[float, float, float, float]:
        """Get geographic bounds (min_lon, min_lat, max_lon, max_lat)"""
        return (
            float(np.nanmin(self.lon)),
            float(np.nanmin(self.lat)),
            float(np.nanmax(self.lon)),
            float(np.nanmax(self.lat))
        )

    def get_data_range(self, variable: str, band_idx: int = 0) -> Tuple[float, float]:
        """
        Get or compute the min/max range for a variable and band.
        Caches the result for consistent normalization across all tiles.

        Args:
            variable: Variable name
            band_idx: Band index for 3D variables

        Returns:
            (min_value, max_value)
        """
        cache_key = f"{variable}_{band_idx}"

        if cache_key not in self.data_ranges:
            logger.info(f"Computing global data range for {variable} band {band_idx}")

            if variable not in self.dataset.variables:
                raise ValueError(f"Variable '{variable}' not found in dataset")

            data_var = self.dataset[variable]

            # Extract nodata value from _FillValue attribute
            nodata_value = None
            if hasattr(data_var, '_FillValue'):
                nodata_value = float(data_var._FillValue)
                logger.info(f"Found _FillValue attribute: {nodata_value}")
            elif hasattr(data_var, 'attrs') and '_FillValue' in data_var.attrs:
                nodata_value = float(data_var.attrs['_FillValue'])
                logger.info(f"Found _FillValue in attrs: {nodata_value}")

            # Cache the nodata value for this variable
            self.nodata_values[variable] = nodata_value

            # Subsample the spatial dims so we don't stream the whole array just to
            # estimate a color range. Cap at ~MAX_SAMPLES points per axis; for remote
            # files (where 'bands' is the contiguous fastest-varying dim) reading the
            # full band is prohibitively slow.
            MAX_SAMPLES = 200
            spatial_dims = [d for d in data_var.dims if d in ('downtrack', 'crosstrack', 'x', 'y', 'lat', 'lon')]
            stride = {}
            for d in spatial_dims:
                n = data_var.sizes[d]
                stride[d] = slice(None, None, max(1, n // MAX_SAMPLES))

            # Handle 3D variables (e.g., radiance with bands dimension)
            if len(data_var.dims) == 3:
                band_dim = [d for d in data_var.dims if d not in ['downtrack', 'crosstrack', 'x', 'y', 'lat', 'lon']][0]
                data = data_var.isel({band_dim: band_idx}).isel(stride).values
            else:
                data = data_var.isel(stride).values

            # Mask using both nodata value and NaN
            if nodata_value is not None:
                valid_mask = (np.isfinite(data)) & (data != nodata_value)
            else:
                valid_mask = np.isfinite(data)

            # Compute percentile-based range for better visualization
            # Use 2-98 percentile to avoid extreme outliers
            valid_data = data[valid_mask]
            if len(valid_data) > 0:
                vmin, vmax = np.percentile(valid_data, [2, 98])
            else:
                vmin, vmax = 0, 1

            self.data_ranges[cache_key] = (float(vmin), float(vmax))
            logger.info(f"Data range for {cache_key}: [{vmin:.4f}, {vmax:.4f}]")

        return self.data_ranges[cache_key]

    def _get_variable(self, variable: str, band_idx: int = None):
        """
        Get a variable DataArray, with optional band selection, using cache.

        This is a medium-impact optimization that avoids repeated file I/O
        and metadata parsing when accessing the same variable multiple times.

        Args:
            variable: Variable name
            band_idx: Optional band index for 3D variables

        Returns:
            xarray.DataArray (with band selected if band_idx provided)
        """
        # Create cache key
        cache_key = f"{variable}_{band_idx}" if band_idx is not None else variable

        if cache_key not in self._variable_cache:
            if variable not in self.dataset.variables:
                raise ValueError(f"Variable '{variable}' not found in dataset")

            data_var = self.dataset[variable]

            # Handle 3D variables with band selection
            if band_idx is not None and len(data_var.dims) == 3:
                # Find band dimension
                band_dim = [d for d in data_var.dims if d not in ['downtrack', 'crosstrack', 'x', 'y', 'lat', 'lon']][0]
                data_var = data_var.isel({band_dim: band_idx})

            # Cache the variable (still lazy - not loaded into memory yet)
            self._variable_cache[cache_key] = data_var
            logger.debug(f"Cached variable: {cache_key}")

        return self._variable_cache[cache_key]

    def query_point(self, lon: float, lat: float, variable: str):
        """
        Query spectral values at a specific geographic point.

        For curvilinear grids: Use 2D lat/lon arrays to find pixel
        For regular grids: Use 1D coordinate arrays to find pixel

        Args:
            lon: Longitude in decimal degrees
            lat: Latitude in decimal degrees
            variable: Variable name to query

        Returns:
            dict with:
                - wavelengths: list of wavelengths (nm)
                - values: list of spectral values at this location
                - units: unit string (e.g., "reflectance", "radiance")
                - location: {"lon": lon, "lat": lat}
                - pixel: {"x": pixel_x, "y": pixel_y}
        """
        logger.info(f"Querying point: lon={lon}, lat={lat}, variable={variable}")

        if variable not in self.dataset.variables:
            raise ValueError(f"Variable '{variable}' not found in dataset")

        data_var = self.dataset[variable]

        # Determine units from variable metadata
        units = data_var.attrs.get('units', 'unknown')
        if 'long_name' in data_var.attrs:
            long_name = data_var.attrs['long_name'].lower()
            if 'reflectance' in long_name:
                units = 'reflectance'
            elif 'radiance' in long_name:
                units = 'radiance'

        # Find pixel coordinates based on grid type
        if self.grid_type == 'curvilinear':
            pixel_x, pixel_y = self._find_pixel_curvilinear(lon, lat)
        elif self.grid_type == 'regular':
            pixel_x, pixel_y = self._find_pixel_regular(lon, lat)
        elif self.grid_type == 'regular_latlon':
            pixel_x, pixel_y = self._find_pixel_regular_latlon(lon, lat)
        else:
            raise ValueError(f"Unknown grid type: {self.grid_type}")

        if pixel_x is None or pixel_y is None:
            raise ValueError(f"Point ({lon}, {lat}) is outside data bounds")

        logger.info(f"Found pixel: x={pixel_x}, y={pixel_y}")

        # Extract spectral data at this pixel
        # Determine band dimension
        if len(data_var.dims) == 3:
            # 3D data: (bands, y, x) or similar
            band_dim = [d for d in data_var.dims if d not in ['downtrack', 'crosstrack', 'x', 'y', 'northing', 'easting', 'lat', 'lon']][0]

            # Extract all bands at this pixel, matching whichever spatial
            # dimension names this variable actually uses
            if self._kerchunk_group is not None and variable in self._kerchunk_group:
                # Fast path: fetch the ~29 chunks spanning all bands at this
                # pixel concurrently via the kerchunk reference index, instead
                # of h5py's slow sequential per-chunk iteration (~2s vs ~40s).
                spectral_data = self._kerchunk_group[variable][:, pixel_y, pixel_x]
            elif 'downtrack' in data_var.dims and 'crosstrack' in data_var.dims:
                spectral_data = data_var.isel(downtrack=pixel_y, crosstrack=pixel_x).values
            elif 'northing' in data_var.dims and 'easting' in data_var.dims:
                spectral_data = data_var.isel(northing=pixel_y, easting=pixel_x).values
            elif 'lat' in data_var.dims and 'lon' in data_var.dims:
                spectral_data = data_var.isel(lat=pixel_y, lon=pixel_x).values
            else:
                spectral_data = data_var.isel(y=pixel_y, x=pixel_x).values

            # spectral_data is now a 1D array of band values
            spectral_values = spectral_data.tolist()

        elif len(data_var.dims) == 2:
            # 2D data: single band
            if 'downtrack' in data_var.dims and 'crosstrack' in data_var.dims:
                value = data_var.isel(downtrack=pixel_y, crosstrack=pixel_x).values
            elif 'northing' in data_var.dims and 'easting' in data_var.dims:
                value = data_var.isel(northing=pixel_y, easting=pixel_x).values
            elif 'lat' in data_var.dims and 'lon' in data_var.dims:
                value = data_var.isel(lat=pixel_y, lon=pixel_x).values
            else:
                value = data_var.isel(y=pixel_y, x=pixel_x).values

            spectral_values = [float(value)]
        else:
            raise ValueError(f"Unexpected number of dimensions: {len(data_var.dims)}")

        # Get wavelengths
        wavelengths = self._get_wavelengths(data_var)

        # Ensure native Python types for JSON serialization. _get_wavelengths
        # and _get_variable can return numpy arrays/scalars (e.g. cached EMIT
        # wavelengths as an ndarray), which FastAPI cannot encode.
        wavelengths = np.asarray(wavelengths).tolist()
        spectral_values = np.asarray(spectral_values).tolist()

        if len(wavelengths) != len(spectral_values):
            logger.warning(f"Wavelength count ({len(wavelengths)}) != value count ({len(spectral_values)})")
            # Generate wavelength indices as fallback
            wavelengths = list(range(len(spectral_values)))

        result = {
            'wavelengths': wavelengths,
            'values': spectral_values,
            'units': str(units),
            'location': {'lon': float(lon), 'lat': float(lat)},
            'pixel': {'x': int(pixel_x), 'y': int(pixel_y)}
        }

        # Per-band metadata and the read pixel's own coordinates, for exports.
        # Only included when the file carries them and they line up with the bands.
        n_bands = len(spectral_values)
        if self.fwhm is not None and len(self.fwhm) == n_bands:
            result['fwhm'] = np.asarray(self.fwhm, dtype=float).tolist()
        if self.good_wavelengths is not None and len(self.good_wavelengths) == n_bands:
            result['good_wavelengths'] = np.asarray(self.good_wavelengths).astype(int).tolist()
        center = self._pixel_center(int(pixel_x), int(pixel_y))
        if center is not None:
            result['pixel_location'] = {'lon': center[0], 'lat': center[1]}
        return result

    def _pixel_center(self, pixel_x: int, pixel_y: int) -> Optional[Tuple[float, float]]:
        """(lon, lat) of a pixel's grid position, for reporting which pixel was read."""
        try:
            if self.grid_type == 'regular_latlon':
                return float(self.lon[pixel_x]), float(self.lat[pixel_y])
            if self.grid_type == 'curvilinear':
                return float(self.lon[pixel_y, pixel_x]), float(self.lat[pixel_y, pixel_x])
            if self.grid_type == 'regular':
                to_wgs84 = Transformer.from_crs(self.crs, 'EPSG:4326', always_xy=True)
                lon, lat = to_wgs84.transform(
                    float(self.easting[pixel_x]), float(self.northing[pixel_y])
                )
                return float(lon), float(lat)
        except (IndexError, TypeError, ValueError):
            logger.debug("Could not resolve pixel centre", exc_info=True)
        return None

    def _find_pixel_curvilinear(self, lon: float, lat: float) -> Tuple[int, int]:
        """
        Find pixel coordinates in curvilinear grid.

        Uses distance-based search in lat/lon arrays.

        Returns:
            (pixel_x, pixel_y) or (None, None) if outside bounds
        """
        if self.lat is None or self.lon is None:
            raise ValueError("Curvilinear grid data (lat/lon) not loaded")

        # Calculate distance from query point to all grid points
        # Simple Euclidean distance in lat/lon space (good enough for small areas)
        distances = np.sqrt((self.lat - lat)**2 + (self.lon - lon)**2)

        # Find minimum distance
        min_idx = np.unravel_index(np.argmin(distances), distances.shape)
        pixel_y, pixel_x = min_idx

        # Check if point is reasonably close (within ~0.1 degrees)
        min_distance = distances[min_idx]
        if min_distance > 0.1:
            logger.warning(f"Point is {min_distance:.4f} degrees from nearest pixel")
            return None, None

        return int(pixel_x), int(pixel_y)

    def _find_pixel_regular(self, lon: float, lat: float) -> Tuple[int, int]:
        """
        Find pixel coordinates in regular grid.

        Transforms lon/lat to projected CRS, then uses searchsorted.

        Returns:
            (pixel_x, pixel_y) or (None, None) if outside bounds
        """
        if self.easting is None or self.northing is None:
            raise ValueError("Regular grid data (easting/northing) not loaded")

        # Transform lon/lat to projected CRS
        if self._transformer is None:
            from pyproj import Transformer
            self._transformer = Transformer.from_crs('EPSG:4326', self.crs, always_xy=True)

        easting, northing = self._transformer.transform(lon, lat)

        # Find pixel indices using searchsorted
        # Handle both ascending and descending coordinate arrays
        e_ascending = self.easting[0] < self.easting[-1]
        n_ascending = self.northing[0] < self.northing[-1]

        if e_ascending:
            pixel_x = np.searchsorted(self.easting, easting)
        else:
            # Descending: reverse, search, then reverse index
            pixel_x = len(self.easting) - np.searchsorted(self.easting[::-1], easting)

        if n_ascending:
            pixel_y = np.searchsorted(self.northing, northing)
        else:
            pixel_y = len(self.northing) - np.searchsorted(self.northing[::-1], northing)

        # Check bounds
        if pixel_x < 0 or pixel_x >= len(self.easting) or pixel_y < 0 or pixel_y >= len(self.northing):
            logger.warning(f"Point ({lon}, {lat}) -> ({easting}, {northing}) is outside data bounds")
            return None, None

        return int(pixel_x), int(pixel_y)

    def _find_pixel_regular_latlon(self, lon: float, lat: float) -> Tuple[int, int]:
        """
        Find pixel coordinates in a regular (already-gridded) lat/lon grid.

        No CRS transform needed - the data is already in EPSG:4326, so this
        just uses searchsorted directly on the 1D lat/lon coordinate arrays.

        Returns:
            (pixel_x, pixel_y) or (None, None) if outside bounds
        """
        if self.lat is None or self.lon is None:
            raise ValueError("Regular lat/lon grid data (lat/lon) not loaded")

        lon_ascending = self.lon[0] < self.lon[-1]
        lat_ascending = self.lat[0] < self.lat[-1]

        if lon_ascending:
            pixel_x = np.searchsorted(self.lon, lon)
        else:
            pixel_x = len(self.lon) - np.searchsorted(self.lon[::-1], lon)

        if lat_ascending:
            pixel_y = np.searchsorted(self.lat, lat)
        else:
            pixel_y = len(self.lat) - np.searchsorted(self.lat[::-1], lat)

        if pixel_x < 0 or pixel_x >= len(self.lon) or pixel_y < 0 or pixel_y >= len(self.lat):
            logger.warning(f"Point ({lon}, {lat}) is outside data bounds")
            return None, None

        return int(pixel_x), int(pixel_y)

    def _get_wavelengths(self, data_var):
        """
        Extract wavelength information from dataset metadata.

        Looks for 'wavelength' variable or coordinate in the dataset.

        Returns:
            list of wavelengths in nm
        """
        # Check if we've already cached wavelengths
        if self.wavelengths is not None:
            return self.wavelengths

        # Look for wavelength variable
        if 'wavelength' in self.dataset.variables:
            wavelengths = self.dataset['wavelength'].values.tolist()
            self.wavelengths = wavelengths
            return wavelengths

        # Look for wavelength coordinate
        if 'wavelength' in self.dataset.coords:
            wavelengths = self.dataset.coords['wavelength'].values.tolist()
            self.wavelengths = wavelengths
            return wavelengths

        # Check if data_var has a wavelength coordinate
        for coord_name in data_var.coords:
            if 'wavelength' in coord_name.lower():
                wavelengths = data_var.coords[coord_name].values.tolist()
                self.wavelengths = wavelengths
                return wavelengths

        # Fallback: use band dimension as indices
        if len(data_var.dims) == 3:
            band_dim = [d for d in data_var.dims if d not in ['downtrack', 'crosstrack', 'x', 'y', 'northing', 'easting', 'lat', 'lon']][0]
            n_bands = data_var.sizes[band_dim]
            logger.warning(f"No wavelength metadata found, using band indices 0-{n_bands-1}")
            return list(range(n_bands))

        return []

    def _calculate_data_spacing_meters(self) -> Tuple[float, float]:
        """
        Calculate native data point spacing in meters.

        For curvilinear grids: samples geodesic distances along middle row/column
        For regular grids: uses coordinate array spacing directly

        Returns:
            (x_spacing_m, y_spacing_m): spacing in meters
        """
        if self.grid_type == 'regular':
            # Simple: projected coordinate spacing is uniform
            easting_spacing = abs(float(self.easting[1] - self.easting[0]))
            northing_spacing = abs(float(self.northing[1] - self.northing[0]))
            return easting_spacing, northing_spacing

        elif self.grid_type == 'regular_latlon':
            # 1D lat/lon coordinate spacing is uniform in degrees; convert the
            # spacing near the grid's midpoint to meters via geodesic distance.
            from pyproj import Geod
            geod = Geod(ellps="WGS84")

            mid_lat = float(self.lat[len(self.lat) // 2])
            mid_lon_idx = len(self.lon) // 2
            _, _, lon_spacing_m = geod.inv(
                float(self.lon[mid_lon_idx]), mid_lat,
                float(self.lon[mid_lon_idx + 1]), mid_lat
            )

            mid_lon = float(self.lon[len(self.lon) // 2])
            mid_lat_idx = len(self.lat) // 2
            _, _, lat_spacing_m = geod.inv(
                mid_lon, float(self.lat[mid_lat_idx]),
                mid_lon, float(self.lat[mid_lat_idx + 1])
            )

            return abs(float(lon_spacing_m)), abs(float(lat_spacing_m))

        else:  # curvilinear grid
            from pyproj import Geod
            geod = Geod(ellps="WGS84")

            # Crosstrack spacing (across columns, middle row)
            mid_row = self.lat.shape[0] // 2
            lons = self.lon[mid_row, :]
            lats = self.lat[mid_row, :]

            crosstrack_distances = []
            for i in range(0, len(lons) - 1, max(1, len(lons) // 20)):  # Sample every ~5%
                _, _, dist = geod.inv(float(lons[i]), float(lats[i]),
                                     float(lons[i+1]), float(lats[i+1]))
                crosstrack_distances.append(dist)
            crosstrack_spacing = float(np.mean(crosstrack_distances))

            # Downtrack spacing (down rows, middle column)
            mid_col = self.lon.shape[1] // 2
            lons = self.lon[:, mid_col]
            lats = self.lat[:, mid_col]

            downtrack_distances = []
            for i in range(0, len(lons) - 1, max(1, len(lons) // 20)):  # Sample every ~5%
                _, _, dist = geod.inv(float(lons[i]), float(lats[i]),
                                     float(lons[i+1]), float(lats[i+1]))
                downtrack_distances.append(dist)
            downtrack_spacing = float(np.mean(downtrack_distances))

            return crosstrack_spacing, downtrack_spacing

    def _calculate_tile_size_meters(self, x: int, y: int, z: int, tms: morecantile.TileMatrixSet) -> Tuple[float, float]:
        """
        Calculate tile geographic extent in meters.

        Args:
            x, y, z: Tile coordinates
            tms: TileMatrixSet defining the tile grid

        Returns:
            (width_m, height_m): tile dimensions in meters
        """
        from pyproj import Geod
        geod = Geod(ellps="WGS84")

        min_lon, min_lat, max_lon, max_lat = self.tile_to_bbox(x, y, z, tms)

        # Width: distance along southern edge
        _, _, width_m = geod.inv(min_lon, min_lat, max_lon, min_lat)

        # Height: distance along western edge
        _, _, height_m = geod.inv(min_lon, min_lat, min_lon, max_lat)

        return float(width_m), float(height_m)

    def _calculate_buffer_size(self, x: int, y: int, z: int, tms: morecantile.TileMatrixSet, tile_size: int = 256) -> int:
        """
        Calculate buffer size based on native data resolution and tile size.

        Adaptive approach: ensures buffer always covers 1.5x the data point spacing,
        regardless of zoom level or dataset resolution.

        Formula: buffer_px = tile_size_px * (data_spacing_m * 1.5) / tile_size_m

        Args:
            x, y, z: Tile coordinates
            tms: TileMatrixSet defining the tile grid
            tile_size: Tile size in pixels (default 256)

        Returns:
            Buffer size in pixels (clamped to [4, 120])
        """
        # Cache data spacing (calculated once per file)
        if not hasattr(self, '_data_spacing_m'):
            self._data_spacing_m = self._calculate_data_spacing_meters()
            logger.info(f"Calculated data spacing: {self._data_spacing_m[0]:.1f}m × {self._data_spacing_m[1]:.1f}m")

        spacing_x, spacing_y = self._data_spacing_m

        # Calculate tile size at this zoom level
        tile_width_m, tile_height_m = self._calculate_tile_size_meters(x, y, z, tms)

        # Calculate buffer needed to cover 1.5 data points
        buffer_x = int(tile_size * (spacing_x * 1.5) / tile_width_m)
        buffer_y = int(tile_size * (spacing_y * 1.5) / tile_height_m)

        # Use the larger buffer (most constraining dimension)
        buffer = max(buffer_x, buffer_y)

        # Clamp to reasonable range
        # Min: 4px (standard minimum)
        # Max: 120px (46.9% of tile, performance/quality limit)
        buffer = max(4, min(buffer, 120))

        logger.debug(f"Adaptive buffer for tile {z}/{x}/{y}: "
                     f"spacing=({spacing_x:.1f}m, {spacing_y:.1f}m), "
                     f"tile_size=({tile_width_m:.1f}m, {tile_height_m:.1f}m), "
                     f"buffer={buffer}px")

        return buffer

    def tile_to_bbox(self, x: int, y: int, z: int, tms: morecantile.TileMatrixSet) -> Tuple[float, float, float, float]:
        """
        Convert tile coordinates to geographic bounding box using TileMatrixSet

        Args:
            x: Tile X coordinate
            y: Tile Y coordinate
            z: Zoom level
            tms: TileMatrixSet defining the tile grid and CRS

        Returns:
            (min_lon, min_lat, max_lon, max_lat) in WGS84
        """
        tile = Tile(x=x, y=y, z=z)
        bounds = tms.bounds(tile)  # Returns WGS84 geographic bounds

        logger.debug(f"tile_to_bbox({z}/{x}/{y}) [{tms.id}] → lon:[{bounds.left:.4f}, {bounds.right:.4f}], lat:[{bounds.bottom:.4f}, {bounds.top:.4f}]")
        return (bounds.left, bounds.bottom, bounds.right, bounds.top)

    def generate_tile(
        self,
        x: int,
        y: int,
        z: int,
        variable: str,
        band_idx: int = 0,
        tile_size: int = 256,
        rescale_min: float = None,
        rescale_max: float = None,
        buffer_pixels: int = 4,
        tileMatrixSetId: str = "WebMercatorQuad",
        rgb_bands=None,
        gamma: float = 1.0
    ) -> bytes:
        """
        Generate a PNG tile for the given coordinates.
        Routes to appropriate method based on grid type.

        Args:
            x: Tile X coordinate
            y: Tile Y coordinate
            z: Zoom level
            variable: Variable name to render
            band_idx: Band index (for 3D variables)
            tile_size: Output tile size in pixels
            rescale_min: Minimum value for color scaling (optional)
            rescale_max: Maximum value for color scaling (optional)
            buffer_pixels: Buffer size in pixels to prevent interpolation seams.
                          Default is 4, but will be automatically calculated based on
                          native data resolution and tile size to ensure seamless rendering.
                          Set explicitly to override adaptive calculation.
            tileMatrixSetId: TileMatrixSet ID (e.g., "WebMercatorQuad", "WGS1984Quad")
            rgb_bands: Three band indices to draw as red, green, blue (optional).
                       Only for regular lat/lon grids; ``band_idx`` is then ignored.
            gamma: Gamma for the RGB stretch (1.0 = linear)

        Returns:
            PNG image bytes
        """
        # Get TileMatrixSet from morecantile
        tms = morecantile.tms.get(tileMatrixSetId)

        if rgb_bands is not None:
            if self.grid_type != 'regular_latlon':
                raise ValueError(
                    f"RGB tiles are only supported for regular lat/lon grids (e.g. EMIT L3), not '{self.grid_type}'"
                )
            return self.generate_regular_latlon_tile(
                x, y, z, variable,
                band_idx=band_idx,
                tile_size=tile_size,
                rescale_min=rescale_min,
                rescale_max=rescale_max,
                tms=tms,
                rgb_bands=rgb_bands,
                gamma=gamma
            )

        if self.grid_type == 'regular':
            # Regular grid - use rasterio reprojection
            return self.generate_regular_tile(
                x, y, z, variable,
                band_idx=band_idx,
                tile_size=tile_size,
                rescale_min=rescale_min,
                rescale_max=rescale_max,
                tms=tms
            )
        elif self.grid_type == 'regular_latlon':
            # Already-gridded lat/lon grid (e.g. EMIT L3) - rasterio reprojection,
            # no GLT/curvilinear step needed
            return self.generate_regular_latlon_tile(
                x, y, z, variable,
                band_idx=band_idx,
                tile_size=tile_size,
                rescale_min=rescale_min,
                rescale_max=rescale_max,
                tms=tms
            )
        elif self.grid_type == 'curvilinear':
            # Check if GLT is available for fast array indexing
            if self.has_glt:
                logger.info(f"Using GLT for fast tile generation")
                return self.generate_curvilinear_tile_glt(
                    x, y, z, variable,
                    band_idx=band_idx,
                    tile_size=tile_size,
                    rescale_min=rescale_min,
                    rescale_max=rescale_max,
                    tms=tms
                )
            else:
                # Curvilinear grid - use interpolation
                logger.info(f"Generating curvilinear tile with interpolation: z={z}, x={x}, y={y}, var={variable}, band={band_idx}")
        else:
            raise ValueError(f"Unknown grid type: {self.grid_type}")

        # Use adaptive buffer size if default value is being used
        # For curvilinear grids, buffer calculated based on data spacing and tile size
        if buffer_pixels == 4:  # Default value
            buffer_pixels = self._calculate_buffer_size(x, y, z, tms)

        # Validate buffer size
        assert buffer_pixels < tile_size / 2, f"buffer_pixels ({buffer_pixels}) must be less than tile_size/2 ({tile_size/2})"

        # Get tile bounds
        min_lon, min_lat, max_lon, max_lat = self.tile_to_bbox(x, y, z, tms)
        logger.info(f"Tile bbox: ({min_lon:.4f}, {min_lat:.4f}, {max_lon:.4f}, {max_lat:.4f})")

        # Calculate buffer in geographic degrees
        buffer_lon = (max_lon - min_lon) * (buffer_pixels / tile_size)
        buffer_lat = (max_lat - min_lat) * (buffer_pixels / tile_size)

        # Expand bbox for data selection (prevents interpolation seams)
        buffered_min_lon = min_lon - buffer_lon
        buffered_max_lon = max_lon + buffer_lon
        buffered_min_lat = min_lat - buffer_lat
        buffered_max_lat = max_lat + buffer_lat

        # Check if tile intersects with data bounds
        data_bounds = self.get_bounds()
        if (max_lon < data_bounds[0] or min_lon > data_bounds[2] or
            max_lat < data_bounds[1] or min_lat > data_bounds[3]):
            logger.info("Tile outside data bounds, returning transparent")
            return self._generate_transparent_tile(tile_size)

        # Get the data variable
        if variable not in self.dataset.variables:
            raise ValueError(f"Variable '{variable}' not found in dataset")

        data_var = self.dataset[variable]

        # Extract nodata value from _FillValue attribute if not already cached
        if variable not in self.nodata_values:
            nodata_value = None
            if hasattr(data_var, '_FillValue'):
                nodata_value = float(data_var._FillValue)
            elif hasattr(data_var, 'attrs') and '_FillValue' in data_var.attrs:
                nodata_value = float(data_var.attrs['_FillValue'])
            self.nodata_values[variable] = nodata_value

        # Handle 3D variables (e.g., radiance with bands dimension)
        if len(data_var.dims) == 3:
            # Select the band
            band_dim = [d for d in data_var.dims if d not in ['downtrack', 'crosstrack']][0]
            data = data_var.isel({band_dim: band_idx}).values
        else:
            data = data_var.values

        # Create mask for valid data points within buffered tile bounds
        # Using buffered bounds ensures adjacent tiles share overlapping data for seamless interpolation
        nodata_value = self.nodata_values.get(variable)
        if nodata_value is not None:
            mask = (
                (self.lat >= buffered_min_lat) & (self.lat <= buffered_max_lat) &
                (self.lon >= buffered_min_lon) & (self.lon <= buffered_max_lon) &
                np.isfinite(self.lat) & np.isfinite(self.lon) &
                np.isfinite(data) & (data != nodata_value)
            )
        else:
            mask = (
                (self.lat >= buffered_min_lat) & (self.lat <= buffered_max_lat) &
                (self.lon >= buffered_min_lon) & (self.lon <= buffered_max_lon) &
                np.isfinite(self.lat) & np.isfinite(self.lon) &
                np.isfinite(data)
            )

        if not np.any(mask):
            logger.info("No valid data points in tile, returning transparent")
            return self._generate_transparent_tile(tile_size)

        # Get valid points
        valid_lon = self.lon[mask]
        valid_lat = self.lat[mask]
        valid_data = data[mask]

        # Create regular grid with buffer to prevent seams at tile edges
        buffered_size = tile_size + 2 * buffer_pixels
        grid_lon = np.linspace(buffered_min_lon, buffered_max_lon, buffered_size)
        grid_lat = np.linspace(buffered_max_lat, buffered_min_lat, buffered_size)  # Top to bottom
        grid_lon_mesh, grid_lat_mesh = np.meshgrid(grid_lon, grid_lat)

        # Interpolate data onto buffered regular grid
        logger.info(f"Interpolating {len(valid_data)} points to {buffered_size}x{buffered_size} grid (with {buffer_pixels}px buffer)")
        grid_data = griddata(
            (valid_lon, valid_lat),
            valid_data,
            (grid_lon_mesh, grid_lat_mesh),
            method='linear',
            fill_value=np.nan
        )

        # Crop to remove buffer and get exact tile boundaries
        # This ensures seamless edges while maintaining exact tile size
        grid_data = grid_data[
            buffer_pixels:-buffer_pixels,
            buffer_pixels:-buffer_pixels
        ]

        # Get normalization range
        if rescale_min is None or rescale_max is None:
            vmin, vmax = self.get_data_range(variable, band_idx)
        else:
            vmin, vmax = rescale_min, rescale_max

        # Get nodata value for this variable (if available)
        nodata_value = self.nodata_values.get(variable)

        # Convert to image
        return self._data_to_png(grid_data, vmin, vmax, nodata_value)

    def generate_curvilinear_tile_glt(
        self,
        x: int,
        y: int,
        z: int,
        variable: str,
        band_idx: int = 0,
        tile_size: int = 256,
        rescale_min: float = None,
        rescale_max: float = None,
        tms: morecantile.TileMatrixSet = None
    ) -> bytes:
        """
        Fast tile generation using Ground Lookup Table (GLT).

        Uses SpectralUtil-inspired approach:
        1. GLT grid is in orthorectified space (e.g., 1881×1201) with known geotransform
        2. Convert tile WGS84 bounds to GLT pixel indices
        3. Extract GLT subset for this tile
        4. Use GLT values to fetch raw sensor data (1280×1242)
        5. Resample orthorectified data to tile size

        This is 10-100x faster than scipy.interpolate.griddata because:
        - GLT lookups are simple array indexing (no spatial search)
        - No need to build KD-trees or compute weights
        - Data is already organized in orthorectified grid

        Args:
            x: Tile X coordinate
            y: Tile Y coordinate
            z: Zoom level
            variable: Variable name to render
            band_idx: Band index (for 3D variables)
            tile_size: Output tile size in pixels
            rescale_min: Minimum value for color scaling (optional)
            rescale_max: Maximum value for color scaling (optional)

        Returns:
            PNG image bytes
        """
        logger.info(f"Generating GLT-based tile: z={z}, x={x}, y={y}, var={variable}, band={band_idx}")

        # Default to WebMercatorQuad if not specified
        if tms is None:
            tms = morecantile.tms.get("WebMercatorQuad")

        # Get tile bounds in WGS84
        min_lon, min_lat, max_lon, max_lat = self.tile_to_bbox(x, y, z, tms)
        logger.debug(f"Tile bbox: ({min_lon:.4f}, {min_lat:.4f}, {max_lon:.4f}, {max_lat:.4f})")

        # Convert WGS84 bounds to GLT pixel indices using the geotransform
        # GLT geotransform: (lon, lat) -> (col, row) in GLT grid
        inv_transform = ~self.glt_transform  # Invert to get geographic -> pixel

        # Get pixel coordinates for tile corners
        min_col, max_row = inv_transform * (min_lon, min_lat)
        max_col, min_row = inv_transform * (max_lon, max_lat)

        # Convert to integer pixel indices (with bounds checking)
        glt_height, glt_width = self.glt_x.shape
        min_col = int(np.floor(max(0, min_col)))
        max_col = int(np.ceil(min(glt_width, max_col)))
        min_row = int(np.floor(max(0, min_row)))
        max_row = int(np.ceil(min(glt_height, max_row)))

        logger.debug(f"GLT pixel range: cols [{min_col}, {max_col}], rows [{min_row}, {max_row}]")

        # Check if tile intersects with GLT grid
        if min_col >= max_col or min_row >= max_row:
            logger.info("Tile outside GLT bounds, returning transparent")
            return self._generate_transparent_tile(tile_size)

        # Extract GLT subset for this tile
        glt_x_subset = self.glt_x[min_row:max_row, min_col:max_col]
        glt_y_subset = self.glt_y[min_row:max_row, min_col:max_col]

        logger.debug(f"GLT subset shape: {glt_x_subset.shape}")

        # Get the data variable
        if variable not in self.dataset.variables:
            raise ValueError(f"Variable '{variable}' not found in dataset")

        data_var = self.dataset[variable]

        # Extract nodata value from _FillValue attribute if not already cached
        if variable not in self.nodata_values:
            nodata_value = None
            if hasattr(data_var, '_FillValue'):
                nodata_value = float(data_var._FillValue)
            elif hasattr(data_var, 'attrs') and '_FillValue' in data_var.attrs:
                nodata_value = float(data_var.attrs['_FillValue'])
            self.nodata_values[variable] = nodata_value
        else:
            nodata_value = self.nodata_values[variable]

        is_3d = len(data_var.dims) == 3
        if is_3d:
            band_dim = [d for d in data_var.dims if d not in ['downtrack', 'crosstrack']][0]

        # Apply orthorectification using GLT (SpectralUtil approach)
        # Create output array in orthorectified space
        ortho_subset = np.full(glt_x_subset.shape, np.nan, dtype=np.float32)

        # GLT values are 1-indexed (or 0 means nodata), convert to 0-indexed
        # Filter valid GLT indices (must be positive and finite)
        valid_glt = np.isfinite(glt_x_subset) & np.isfinite(glt_y_subset) & (glt_x_subset > 0) & (glt_y_subset > 0)

        if np.any(valid_glt):
            # Convert to 0-indexed (glt_y -> downtrack row, glt_x -> crosstrack col)
            glt_x_idx = (np.abs(glt_x_subset[valid_glt]) - 1).astype(int)
            glt_y_idx = (np.abs(glt_y_subset[valid_glt]) - 1).astype(int)

            # Sensor grid dimensions (downtrack, crosstrack)
            sensor_rows = data_var.sizes['downtrack']
            sensor_cols = data_var.sizes['crosstrack']

            # Bounds check against the full sensor grid
            valid_bounds = (
                (glt_y_idx >= 0) & (glt_y_idx < sensor_rows) &
                (glt_x_idx >= 0) & (glt_x_idx < sensor_cols)
            )

            if np.any(valid_bounds):
                by = glt_y_idx[valid_bounds]
                bx = glt_x_idx[valid_bounds]

                # Only read the sensor-space bounding box this tile touches, for the
                # single band requested. Avoids pulling the full band across the swath —
                # critical for remote (S3/HTTPS) reads where 'bands' is the contiguous
                # fastest-varying dimension.
                sy0, sy1 = int(by.min()), int(by.max()) + 1
                sx0, sx1 = int(bx.min()), int(bx.max()) + 1

                window = data_var.isel(
                    downtrack=slice(sy0, sy1),
                    crosstrack=slice(sx0, sx1),
                )
                if is_3d:
                    window = window.isel({band_dim: band_idx})
                window_data = window.values

                # Fetch values from the window using indices offset to the window origin
                fetched_data = window_data[by - sy0, bx - sx0]

                # Map valid_bounds back to the ortho_subset coordinates
                output_mask = np.zeros(ortho_subset.shape, dtype=bool)
                output_mask[valid_glt] = valid_bounds

                # Assign the fetched data to the correct positions
                ortho_subset[output_mask] = fetched_data

        logger.debug(f"Orthorectified subset: {np.sum(np.isfinite(ortho_subset))} valid pixels out of {ortho_subset.size}")

        # Check if we have any valid data
        if not np.any(np.isfinite(ortho_subset)):
            logger.info("No valid data in GLT subset, returning transparent")
            return self._generate_transparent_tile(tile_size)

        # Resample using rasterio reproject for proper geospatial transform
        # This correctly handles the coordinate transformation from GLT grid to TMS tile

        # Create affine transform for the GLT subset
        # The subset starts at (min_row, min_col) in the full GLT
        glt_subset_transform = self.glt_transform * Affine.translation(min_col, min_row)

        # Create destination transform using TileMatrixSet
        # Get tile bounds in TMS's native CRS
        tile_obj = Tile(x=x, y=y, z=z)
        xy_bbox = tms.xy_bounds(tile_obj)

        # Tile transform using TMS's CRS bounds
        pixel_width = (xy_bbox.right - xy_bbox.left) / tile_size
        pixel_height = (xy_bbox.top - xy_bbox.bottom) / tile_size
        dst_transform = Affine.translation(xy_bbox.left, xy_bbox.top) * Affine.scale(pixel_width, -pixel_height)

        # Initialize output array
        tile_data = np.full((tile_size, tile_size), np.nan, dtype=np.float32)

        # Reproject using rasterio
        # Convert TMS CRS to rasterio-compatible format
        dst_crs = tms.rasterio_crs
        reproject(
            source=ortho_subset,
            destination=tile_data,
            src_transform=glt_subset_transform,
            src_crs="EPSG:4326",
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
            src_nodata=np.nan,
            dst_nodata=np.nan
        )

        logger.info(f"GLT tile complete: {np.sum(np.isfinite(tile_data))} valid pixels")

        # Get normalization range
        if rescale_min is None or rescale_max is None:
            vmin, vmax = self.get_data_range(variable, band_idx)
        else:
            vmin, vmax = rescale_min, rescale_max

        # Get nodata value for this variable (if available)
        nodata_value = self.nodata_values.get(variable)

        # Convert to image
        return self._data_to_png(tile_data, vmin, vmax, nodata_value)

    def generate_regular_tile(
        self,
        x: int,
        y: int,
        z: int,
        variable: str,
        band_idx: int = 0,
        tile_size: int = 256,
        rescale_min: float = None,
        rescale_max: float = None,
        tms: morecantile.TileMatrixSet = None
    ) -> bytes:
        """
        Generate tile for regular grid using rasterio reprojection with spatial subsetting.

        Optimized approach:
        1. Calculate tile bounds in source CRS
        2. Extract only the subset of source data needed for this tile (with buffer)
        3. Reproject the subset (much faster than reprojecting entire dataset)
        4. This provides 10-40× speedup by reducing data processed per tile

        Args:
            x: Tile X coordinate
            y: Tile Y coordinate
            z: Zoom level
            variable: Variable name to render
            band_idx: Band index (for 3D variables)
            tile_size: Output tile size in pixels
            rescale_min: Minimum value for color scaling (optional)
            rescale_max: Maximum value for color scaling (optional)

        Returns:
            PNG image bytes
        """
        t0 = time.perf_counter()
        logger.debug(f"Generating regular grid tile: z={z}, x={x}, y={y}, var={variable}, band={band_idx}")

        # Default to WebMercatorQuad if not specified
        if tms is None:
            tms = morecantile.tms.get("WebMercatorQuad")

        # Get tile bounds in geographic coordinates
        min_lon, min_lat, max_lon, max_lat = self.tile_to_bbox(x, y, z, tms)
        logger.debug(f"Tile geographic bbox: ({min_lon:.6f}, {min_lat:.6f}, {max_lon:.6f}, {max_lat:.6f})")

        # Check if tile intersects with data bounds in projected space
        # Transform tile corners to the source CRS
        if self._transformer is None:
            self._transformer = Transformer.from_crs("EPSG:4326", self.crs, always_xy=True)

        # Transform tile corners
        tile_corners_e = []
        tile_corners_n = []
        for lon, lat in [(min_lon, min_lat), (max_lon, min_lat), (min_lon, max_lat), (max_lon, max_lat)]:
            e, n = self._transformer.transform(lon, lat)
            tile_corners_e.append(e)
            tile_corners_n.append(n)

        tile_min_e, tile_max_e = min(tile_corners_e), max(tile_corners_e)
        tile_min_n, tile_max_n = min(tile_corners_n), max(tile_corners_n)

        data_min_e, data_max_e = self.easting.min(), self.easting.max()
        data_min_n, data_max_n = self.northing.min(), self.northing.max()

        if (tile_max_e < data_min_e or tile_min_e > data_max_e or
            tile_max_n < data_min_n or tile_min_n > data_max_n):
            logger.debug("Tile outside data bounds, returning transparent")
            return self._generate_transparent_tile(tile_size)

        # Get data variable using cache (medium-impact optimization)
        data_var = self._get_variable(variable, band_idx=band_idx)

        # Extract nodata value if not already cached
        if variable not in self.nodata_values:
            nodata_value = None
            if hasattr(data_var, '_FillValue'):
                nodata_value = float(data_var._FillValue)
            elif hasattr(data_var, 'attrs') and '_FillValue' in data_var.attrs:
                nodata_value = float(data_var.attrs['_FillValue'])
            self.nodata_values[variable] = nodata_value
        else:
            nodata_value = self.nodata_values[variable]

        t1 = time.perf_counter()

        # OPTIMIZATION: Extract spatial subset instead of loading full array
        # Calculate buffer to prevent edge artifacts (10% of tile extent)
        buffer_factor = 0.15  # 15% buffer for safety
        extent_e = tile_max_e - tile_min_e
        extent_n = tile_max_n - tile_min_n

        buffered_min_e = tile_min_e - extent_e * buffer_factor
        buffered_max_e = tile_max_e + extent_e * buffer_factor
        buffered_min_n = tile_min_n - extent_n * buffer_factor
        buffered_max_n = tile_max_n + extent_n * buffer_factor

        # Find indices in coordinate arrays
        # Handle both ascending and descending coordinate arrays
        e_ascending = self.easting[0] < self.easting[-1]
        n_ascending = self.northing[0] < self.northing[-1]

        if e_ascending:
            min_col = np.searchsorted(self.easting, buffered_min_e, side='left')
            max_col = np.searchsorted(self.easting, buffered_max_e, side='right')
        else:
            # Descending easting array - reverse the search
            max_col = np.searchsorted(self.easting[::-1], buffered_min_e, side='left')
            min_col = np.searchsorted(self.easting[::-1], buffered_max_e, side='right')
            # Convert indices back to forward array indices
            max_col = len(self.easting) - max_col
            min_col = len(self.easting) - min_col

        if n_ascending:
            min_row = np.searchsorted(self.northing, buffered_min_n, side='left')
            max_row = np.searchsorted(self.northing, buffered_max_n, side='right')
        else:
            # Descending northing array - reverse the search
            max_row = np.searchsorted(self.northing[::-1], buffered_min_n, side='left')
            min_row = np.searchsorted(self.northing[::-1], buffered_max_n, side='right')
            # Convert indices back to forward array indices
            max_row = len(self.northing) - max_row
            min_row = len(self.northing) - min_row

        # Clamp to array bounds
        min_col = max(0, min_col)
        max_col = min(len(self.easting), max_col)
        min_row = max(0, min_row)
        max_row = min(len(self.northing), max_row)

        # Check if we have a valid subset
        if min_col >= max_col or min_row >= max_row:
            logger.debug("Empty subset after buffering, returning transparent")
            return self._generate_transparent_tile(tile_size)

        # Extract subset of coordinate arrays
        easting_subset = self.easting[min_col:max_col]
        northing_subset = self.northing[min_row:max_row]

        # Extract spatial subset of data (lazy load only what we need)
        # Note: y dimension corresponds to northing, x to easting
        source_subset = data_var.isel(y=slice(min_row, max_row), x=slice(min_col, max_col)).values

        t2 = time.perf_counter()

        # Create source affine transform from coordinate arrays
        # Note: northing might be in descending order (north to south)
        e_spacing = self.easting[1] - self.easting[0]
        n_spacing = self.northing[1] - self.northing[0]

        # Affine transform for the subset (use subset's origin)
        # Format: Affine(pixel_width, 0, x_origin, 0, pixel_height, y_origin)
        src_transform = Affine(e_spacing, 0, easting_subset[0],
                              0, n_spacing, northing_subset[0])

        logger.debug(f"Subset size: {source_subset.shape} from full {data_var.shape}, transform: {src_transform}")

        # Create destination transform using TileMatrixSet
        # Get tile bounds in TMS's native CRS
        tile_obj = Tile(x=x, y=y, z=z)
        xy_bbox = tms.xy_bounds(tile_obj)

        # Tile transform using TMS's CRS
        pixel_width = (xy_bbox.right - xy_bbox.left) / tile_size
        pixel_height = (xy_bbox.top - xy_bbox.bottom) / tile_size
        dst_transform = Affine.translation(xy_bbox.left, xy_bbox.top) * Affine.scale(pixel_width, -pixel_height)

        logger.debug(f"Destination transform: {dst_transform}")

        # Initialize output array
        tile_data = np.full((tile_size, tile_size), np.nan, dtype=np.float32)

        # Reproject using rasterio (now with subset instead of full array)
        # This handles all coordinate transformations robustly
        # Convert TMS CRS to rasterio-compatible format
        dst_crs = tms.rasterio_crs
        reproject(
            source=source_subset,  # ← Optimized: reproject subset only
            destination=tile_data,
            src_transform=src_transform,
            src_crs=self.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
            src_nodata=nodata_value if nodata_value is not None else np.nan,
            dst_nodata=np.nan
        )

        t3 = time.perf_counter()

        logger.info(f"Regular grid tile z={z}, x={x}, y={y}: "
                   f"setup={1000*(t1-t0):.1f}ms, "
                   f"subset={1000*(t2-t1):.1f}ms ({source_subset.shape[0]}×{source_subset.shape[1]} from {data_var.shape[0]}×{data_var.shape[1]}), "
                   f"reproject={1000*(t3-t2):.1f}ms, "
                   f"total={1000*(t3-t0):.1f}ms, "
                   f"valid_pixels={np.sum(np.isfinite(tile_data))}")

        logger.debug(f"Reprojection complete: {np.sum(np.isfinite(tile_data))} valid pixels")

        # Get normalization range
        if rescale_min is None or rescale_max is None:
            vmin, vmax = self.get_data_range(variable, band_idx)
        else:
            vmin, vmax = rescale_min, rescale_max

        t4 = time.perf_counter()

        # Convert to PNG (reuse existing method)
        png_bytes = self._data_to_png(tile_data, vmin, vmax, nodata_value)

        t5 = time.perf_counter()

        logger.info(f"Regular grid tile complete: total={1000*(t5-t0):.1f}ms (subset={1000*(t2-t1):.1f}ms, reproject={1000*(t3-t2):.1f}ms, png={1000*(t5-t4):.1f}ms)")

        return png_bytes

    def generate_regular_latlon_tile(
        self,
        x: int,
        y: int,
        z: int,
        variable: str,
        band_idx: int = 0,
        tile_size: int = 256,
        rescale_min: float = None,
        rescale_max: float = None,
        tms: morecantile.TileMatrixSet = None,
        rgb_bands=None,
        gamma: float = 1.0
    ) -> bytes:
        """
        Generate tile for an already-gridded regular lat/lon product (e.g. EMIT
        L3 mosaics) using rasterio reprojection with spatial subsetting.

        With ``rgb_bands`` (three band indices) the tile is a colour image of those
        bands, stretched linearly between rescale_min and rescale_max (the same
        range for all three) with ``gamma``; ``band_idx`` is then ignored.

        Same approach as generate_regular_tile, but the source grid is already
        in EPSG:4326 (1D lat/lon coordinates), so tile bounds need no CRS
        transform before being compared against the source coordinate arrays.

        Args:
            x: Tile X coordinate
            y: Tile Y coordinate
            z: Zoom level
            variable: Variable name to render
            band_idx: Band index (for 3D variables)
            tile_size: Output tile size in pixels
            rescale_min: Minimum value for color scaling (optional)
            rescale_max: Maximum value for color scaling (optional)

        Returns:
            PNG image bytes
        """
        t0 = time.perf_counter()
        logger.debug(f"Generating regular lat/lon tile: z={z}, x={x}, y={y}, var={variable}, band={band_idx}")

        if tms is None:
            tms = morecantile.tms.get("WebMercatorQuad")

        # Tile bounds are already in EPSG:4326 - same CRS as self.lat/self.lon
        min_lon, min_lat, max_lon, max_lat = self.tile_to_bbox(x, y, z, tms)
        logger.debug(f"Tile geographic bbox: ({min_lon:.6f}, {min_lat:.6f}, {max_lon:.6f}, {max_lat:.6f})")

        data_min_lon, data_max_lon = self.lon.min(), self.lon.max()
        data_min_lat, data_max_lat = self.lat.min(), self.lat.max()

        if (max_lon < data_min_lon or min_lon > data_max_lon or
            max_lat < data_min_lat or min_lat > data_max_lat):
            logger.debug("Tile outside data bounds, returning transparent")
            return self._generate_transparent_tile(tile_size)

        # Get data variable using cache (medium-impact optimization)
        if rgb_bands is not None:
            rgb_bands = [int(b) for b in rgb_bands]
            data_vars = [self._get_variable(variable, band_idx=b) for b in rgb_bands]
            data_var = data_vars[0]
        else:
            data_var = self._get_variable(variable, band_idx=band_idx)

        # Extract nodata value if not already cached
        if variable not in self.nodata_values:
            nodata_value = None
            if hasattr(data_var, '_FillValue'):
                nodata_value = float(data_var._FillValue)
            elif hasattr(data_var, 'attrs') and '_FillValue' in data_var.attrs:
                nodata_value = float(data_var.attrs['_FillValue'])
            self.nodata_values[variable] = nodata_value
        else:
            nodata_value = self.nodata_values[variable]

        t1 = time.perf_counter()

        # OPTIMIZATION: Extract spatial subset instead of loading full array
        buffer_factor = 0.15  # 15% buffer for safety
        extent_lon = max_lon - min_lon
        extent_lat = max_lat - min_lat

        buffered_min_lon = min_lon - extent_lon * buffer_factor
        buffered_max_lon = max_lon + extent_lon * buffer_factor
        buffered_min_lat = min_lat - extent_lat * buffer_factor
        buffered_max_lat = max_lat + extent_lat * buffer_factor

        # Find indices in coordinate arrays - handle both ascending/descending
        lon_ascending = self.lon[0] < self.lon[-1]
        lat_ascending = self.lat[0] < self.lat[-1]

        if lon_ascending:
            min_col = np.searchsorted(self.lon, buffered_min_lon, side='left')
            max_col = np.searchsorted(self.lon, buffered_max_lon, side='right')
        else:
            max_col = np.searchsorted(self.lon[::-1], buffered_min_lon, side='left')
            min_col = np.searchsorted(self.lon[::-1], buffered_max_lon, side='right')
            max_col = len(self.lon) - max_col
            min_col = len(self.lon) - min_col

        if lat_ascending:
            min_row = np.searchsorted(self.lat, buffered_min_lat, side='left')
            max_row = np.searchsorted(self.lat, buffered_max_lat, side='right')
        else:
            max_row = np.searchsorted(self.lat[::-1], buffered_min_lat, side='left')
            min_row = np.searchsorted(self.lat[::-1], buffered_max_lat, side='right')
            max_row = len(self.lat) - max_row
            min_row = len(self.lat) - min_row

        # Clamp to array bounds
        min_col = max(0, min_col)
        max_col = min(len(self.lon), max_col)
        min_row = max(0, min_row)
        max_row = min(len(self.lat), max_row)

        if min_col >= max_col or min_row >= max_row:
            logger.debug("Empty subset after buffering, returning transparent")
            return self._generate_transparent_tile(tile_size)

        lon_subset = self.lon[min_col:max_col]
        lat_subset = self.lat[min_row:max_row]

        # Extract spatial subset of data (lazy load only what we need)
        window = dict(lat=slice(min_row, max_row), lon=slice(min_col, max_col))
        if rgb_bands is not None:
            # One window per band, read together so the chunk fetches overlap
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=len(data_vars)) as pool:
                subsets = list(pool.map(lambda dv: dv.isel(**window).values, data_vars))
            source_subset = subsets[0]
        else:
            source_subset = data_var.isel(**window).values

        t2 = time.perf_counter()

        # Create source affine transform from coordinate arrays (degrees)
        lon_spacing = self.lon[1] - self.lon[0]
        lat_spacing = self.lat[1] - self.lat[0]

        src_transform = Affine(lon_spacing, 0, lon_subset[0],
                              0, lat_spacing, lat_subset[0])

        logger.debug(f"Subset size: {source_subset.shape} from full {data_var.shape}, transform: {src_transform}")

        # Create destination transform using TileMatrixSet
        tile_obj = Tile(x=x, y=y, z=z)
        xy_bbox = tms.xy_bounds(tile_obj)

        pixel_width = (xy_bbox.right - xy_bbox.left) / tile_size
        pixel_height = (xy_bbox.top - xy_bbox.bottom) / tile_size
        dst_transform = Affine.translation(xy_bbox.left, xy_bbox.top) * Affine.scale(pixel_width, -pixel_height)

        logger.debug(f"Destination transform: {dst_transform}")

        dst_crs = tms.rasterio_crs

        def warp(subset):
            out = np.full((tile_size, tile_size), np.nan, dtype=np.float32)
            reproject(
                source=subset,
                destination=out,
                src_transform=src_transform,
                src_crs='EPSG:4326',
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                resampling=Resampling.bilinear,
                src_nodata=nodata_value if nodata_value is not None else np.nan,
                dst_nodata=np.nan
            )
            return out

        if rgb_bands is not None:
            tile_planes = [warp(sub) for sub in subsets]
            tile_data = tile_planes[0]
        else:
            tile_data = warp(source_subset)

        t3 = time.perf_counter()

        logger.info(f"Regular lat/lon tile z={z}, x={x}, y={y}: "
                   f"setup={1000*(t1-t0):.1f}ms, "
                   f"subset={1000*(t2-t1):.1f}ms ({source_subset.shape[0]}×{source_subset.shape[1]} from {data_var.shape[0]}×{data_var.shape[1]}), "
                   f"reproject={1000*(t3-t2):.1f}ms, "
                   f"valid_pixels={np.sum(np.isfinite(tile_data))}")

        # Get normalization range
        if rescale_min is None or rescale_max is None:
            vmin, vmax = self.get_data_range(variable, rgb_bands[0] if rgb_bands is not None else band_idx)
        else:
            vmin, vmax = rescale_min, rescale_max

        t4 = time.perf_counter()

        if rgb_bands is not None:
            png_bytes = self._data_to_rgb_png(tile_planes, vmin, vmax, gamma, nodata_value)
        else:
            png_bytes = self._data_to_png(tile_data, vmin, vmax, nodata_value)

        t5 = time.perf_counter()

        logger.info(f"Regular lat/lon tile complete: total={1000*(t5-t0):.1f}ms (subset={1000*(t2-t1):.1f}ms, reproject={1000*(t3-t2):.1f}ms, png={1000*(t5-t4):.1f}ms)")

        return png_bytes

    def _data_to_rgb_png(self, planes, vmin: float, vmax: float, gamma: float = 1.0,
                         nodata_value: float = None) -> bytes:
        """
        Three 2D arrays (red, green, blue) to an RGBA PNG: one linear stretch from
        [vmin, vmax] to 0-255 for all three, then gamma (``x ** (1 / gamma)``).

        Matches the emit-data-streamer's min/max stretch. A pixel with no data in
        all three channels is transparent; a channel that is missing on its own
        draws as 0.
        """
        valid = []
        for plane in planes:
            ok = np.isfinite(plane)
            if nodata_value is not None:
                ok &= plane != nodata_value
            valid.append(ok)
        any_valid = valid[0] | valid[1] | valid[2]
        if not np.any(any_valid):
            return self._generate_transparent_tile(planes[0].shape[0])

        span = vmax - vmin
        height, width = planes[0].shape
        img_array = np.zeros((height, width, 4), dtype=np.uint8)
        for channel, (plane, ok) in enumerate(zip(planes, valid)):
            if span > 0:
                unit = np.clip((np.where(ok, plane, vmin) - vmin) / span, 0.0, 1.0)
            else:
                unit = np.where(ok, 0.5, 0.0)
            if gamma and gamma != 1.0:
                unit = np.power(unit, 1.0 / gamma)
            img_array[:, :, channel] = np.where(ok, np.round(unit * 255.0), 0).astype(np.uint8)
        img_array[:, :, 3] = np.where(any_valid, 255, 0)

        buffer = BytesIO()
        Image.fromarray(img_array, mode='RGBA').save(buffer, format='PNG', compress_level=1, optimize=False)
        return buffer.getvalue()

    def _data_to_png(self, data: np.ndarray, vmin: float, vmax: float, nodata_value: float = None) -> bytes:
        """
        Convert data array to PNG bytes with grayscale colormap

        Args:
            data: 2D numpy array
            vmin: Minimum value for normalization
            vmax: Maximum value for normalization
            nodata_value: Optional nodata value from _FillValue attribute

        Returns:
            PNG bytes
        """
        # Handle NaN values and nodata
        if nodata_value is not None:
            valid_mask = np.isfinite(data) & (data != nodata_value)
        else:
            valid_mask = np.isfinite(data)

        if not np.any(valid_mask):
            return self._generate_transparent_tile(data.shape[0])

        # Normalize to 0-255 using fixed min/max
        # Handle case where vmax == vmin to avoid division by zero
        if vmax - vmin > 0:
            # Use np.where to handle NaN values properly
            normalized = np.where(
                valid_mask,
                np.clip((data - vmin) / (vmax - vmin) * 255, 0, 255),
                0  # Set invalid values to 0
            ).astype(np.uint8)
        else:
            # If all values are the same, set to middle gray
            normalized = np.where(valid_mask, 128, 0).astype(np.uint8)

        # Create RGBA image (grayscale with alpha channel)
        img_array = np.zeros((data.shape[0], data.shape[1], 4), dtype=np.uint8)
        img_array[:, :, 0] = normalized  # R
        img_array[:, :, 1] = normalized  # G
        img_array[:, :, 2] = normalized  # B
        img_array[:, :, 3] = np.where(valid_mask, 255, 0)  # Alpha (transparent for NaN)

        # Convert to PNG with optimized compression settings
        img = Image.fromarray(img_array, mode='RGBA')
        buffer = BytesIO()
        # Use compress_level=1 and optimize=False for faster encoding
        # Results in slightly larger files (~10-20%) but significantly faster
        img.save(buffer, format='PNG', compress_level=1, optimize=False)
        return buffer.getvalue()

    def _generate_transparent_tile(self, size: int) -> bytes:
        """Generate a transparent PNG tile"""
        img = Image.new('RGBA', (size, size), (0, 0, 0, 0))
        buffer = BytesIO()
        img.save(buffer, format='PNG')
        return buffer.getvalue()

    def close(self):
        """Close the dataset"""
        if self.dataset:
            self.dataset.close()
