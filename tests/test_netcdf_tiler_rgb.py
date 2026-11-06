"""RGB tiles for regular lat/lon NetCDF files (EMIT L3 style). Offline: a small synthetic file."""
import io
import math

import numpy as np
import pytest
import xarray as xr
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from titiler.multidim import netcdf_router
from titiler.multidim.netcdf_tiler import NetCDFTiler

NBANDS = 12
BAD_BAND = 2  # 500 nm


def _make_nc(path, grid="latlon"):
    ny, nx = 120, 140
    lat = 5.0 - 0.004 * np.arange(ny)
    lon = 10.0 + 0.004 * np.arange(nx)
    wl = 400.0 + 50.0 * np.arange(NBANDS)
    good = np.ones(NBANDS, dtype=np.int8)
    good[BAD_BAND] = 0
    cube = np.stack([np.full((ny, nx), (b + 1) / 20.0, dtype=np.float32) for b in range(NBANDS)])
    cube[:, :10, :10] = -9999.0  # no data in every band
    cube[3, 20:30, 20:30] = -9999.0  # no data in band 3 only
    ds = xr.Dataset(
        {"reflectance": (("bands", "lat", "lon"), cube, {"units": "unitless"})},
        coords={"lat": lat, "lon": lon, "bands": np.arange(NBANDS)},
    )
    ds["reflectance"].encoding["_FillValue"] = np.float32(-9999.0)
    ds.to_netcdf(path, engine="h5netcdf")
    params = xr.Dataset(
        {
            "wavelengths": (("bands",), wl),
            "fwhm": (("bands",), np.full(NBANDS, 7.0)),
            "good_wavelengths": (("bands",), good),
        }
    )
    params.to_netcdf(path, engine="h5netcdf", mode="a", group="sensor_band_parameters")
    return str(path)


@pytest.fixture(scope="module")
def nc(tmp_path_factory):
    return _make_nc(tmp_path_factory.mktemp("rgb") / "synth.nc")


@pytest.fixture(scope="module")
def tiler(nc):
    return NetCDFTiler(nc)


def _tile_xy(z=11, lon=10.28, lat=4.76):
    n = 2**z
    return z, int((lon + 180) / 360 * n), int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)


def _pixels(png):
    return np.array(Image.open(io.BytesIO(png)).convert("RGBA"))


def _full_data_tile(tiler, **kw):
    z, x, y = _tile_xy()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            a = _pixels(tiler.generate_tile(x + dx, y + dy, z, "reflectance", **kw))
            if (a[..., 3] > 0).mean() > 0.3:
                return a
    raise AssertionError("no tile with data found")


def test_channels_come_from_the_requested_bands(tiler):
    a = _full_data_tile(tiler, rescale_min=0.0, rescale_max=0.6, rgb_bands=[8, 4, 0])
    op = a[..., 3] > 0
    r, g, b = (a[..., i][op].mean() for i in range(3))
    assert r > g > b
    assert abs(r - 0.45 / 0.6 * 255) < 3 and abs(g - 0.25 / 0.6 * 255) < 3 and abs(b - 0.05 / 0.6 * 255) < 3


def test_swapping_the_bands_swaps_the_channels(tiler):
    fwd = _full_data_tile(tiler, rescale_min=0.0, rescale_max=0.6, rgb_bands=[8, 4, 0])
    rev = _full_data_tile(tiler, rescale_min=0.0, rescale_max=0.6, rgb_bands=[0, 4, 8])
    op = fwd[..., 3] > 0
    assert abs(float(fwd[..., 0][op].mean()) - float(rev[..., 2][op].mean())) < 2


def test_one_stretch_is_shared_by_all_three_channels(tiler):
    a = _full_data_tile(tiler, rescale_min=0.0, rescale_max=0.5, rgb_bands=[4, 4, 4])
    op = a[..., 3] > 0
    assert np.array_equal(a[..., 0][op], a[..., 1][op]) and np.array_equal(a[..., 1][op], a[..., 2][op])


def test_values_outside_the_range_clip(tiler):
    hi = _full_data_tile(tiler, rescale_min=0.0, rescale_max=0.05, rgb_bands=[8, 4, 0])
    lo = _full_data_tile(tiler, rescale_min=0.5, rescale_max=0.9, rgb_bands=[8, 4, 0])
    assert (hi[..., :3][hi[..., 3] > 0] == 255).all()
    assert (lo[..., :3][lo[..., 3] > 0] == 0).all()


def test_gamma_changes_mid_tones_but_not_the_ends(tiler):
    lin = _full_data_tile(tiler, rescale_min=0.0, rescale_max=0.6, rgb_bands=[8, 4, 0], gamma=1.0)
    brighter = _full_data_tile(tiler, rescale_min=0.0, rescale_max=0.6, rgb_bands=[8, 4, 0], gamma=2.0)
    op = lin[..., 3] > 0
    assert brighter[..., 1][op].mean() > lin[..., 1][op].mean()  # gamma > 1 lifts mid-tones
    sat = _full_data_tile(tiler, rescale_min=0.0, rescale_max=0.05, rgb_bands=[8, 4, 0], gamma=2.0)
    assert (sat[..., :3][sat[..., 3] > 0] == 255).all()  # the top end stays at the top


def test_no_data_in_all_channels_is_transparent_and_in_one_channel_draws_zero(tiler):
    nodata = -9999.0
    r = np.array([[0.3, nodata, nodata, np.nan]], dtype=np.float32)
    g = np.array([[0.3, 0.3, nodata, np.nan]], dtype=np.float32)
    b = np.array([[0.3, nodata, nodata, np.nan]], dtype=np.float32)
    a = _pixels(tiler._data_to_rgb_png([r, g, b], 0.0, 0.6, 1.0, nodata))
    assert a.shape[:2] == (1, 4)
    assert list(a[0, 0]) == [128, 128, 128, 255]      # all three present
    assert list(a[0, 1]) == [0, 128, 0, 255]          # only green present: red and blue draw 0, pixel stays opaque
    assert a[0, 2, 3] == 0                            # nothing present in any channel: transparent
    assert a[0, 3, 3] == 0                            # NaN counts as no data too


def test_all_no_data_tile_is_fully_transparent(tiler):
    far = tiler.generate_tile(1, 1, 8, "reflectance", rescale_min=0.0, rescale_max=0.6, rgb_bands=[1, 2, 3])
    assert (_pixels(far)[..., 3] == 0).all()


def test_wavelengths_resolve_to_the_nearest_good_band(tiler):
    assert tiler.resolve_rgb_bands([650, 550, 450]) == [5, 3, 1]
    # 500 nm is band 2, which the file flags as bad: the nearest good band is used instead
    assert BAD_BAND not in tiler.resolve_rgb_bands([500])
    assert tiler.resolve_rgb_bands([500])[0] in (1, 3)


def test_no_wavelengths_means_no_wavelength_lookup(nc):
    t = NetCDFTiler(nc)
    t.wavelengths = None
    with pytest.raises(ValueError, match="no band wavelengths"):
        t.resolve_rgb_bands([650, 560, 470])


def test_rgb_is_refused_for_other_grid_types(nc):
    t = NetCDFTiler(nc)
    t.grid_type = "curvilinear"
    with pytest.raises(ValueError, match="only supported for regular lat/lon"):
        t.generate_tile(1, 1, 8, "reflectance", rgb_bands=[1, 2, 3])


def test_single_band_tiles_are_unchanged_by_rgb_support(tiler):
    z, x, y = _tile_xy()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            png = tiler.generate_tile(x + dx, y + dy, z, "reflectance", band_idx=5, rescale_min=0.0, rescale_max=0.6)
            a = _pixels(png)
            assert (a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all()  # still grey


# --- the HTTP layer -------------------------------------------------------------------------
@pytest.fixture(scope="module")
def client(nc):
    app = FastAPI()
    app.include_router(netcdf_router.router)
    netcdf_router._tilers.clear()
    return TestClient(app)


def _url(nc, **q):
    z, x, y = _tile_xy()
    params = {"url": nc, "variable": "reflectance", "rescale_min": 0, "rescale_max": 0.6, **q}
    return f"/netcdf/tiles/WebMercatorQuad/{z}/{x}/{y}.png", params


def test_http_rgb_bands_returns_a_colour_png(client, nc):
    path, params = _url(nc, rgb_bands="8,4,0")
    r = client.get(path, params=params)
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    a = _pixels(r.content)
    op = a[..., 3] > 0
    assert op.any() and a[..., 0][op].mean() > a[..., 2][op].mean()


def test_http_rgb_nm_matches_the_equivalent_bands(client, nc):
    p1, q1 = _url(nc, rgb_nm="650,550,450")
    p2, q2 = _url(nc, rgb_bands="5,3,1")
    assert client.get(p1, params=q1).content == client.get(p2, params=q2).content


@pytest.mark.parametrize(
    "extra, message",
    [
        ({"rgb_bands": "1,2"}, "exactly three"),
        ({"rgb_bands": "1,2,3,4"}, "exactly three"),
        ({"rgb_bands": "a,b,c"}, "integers"),
        ({"rgb_bands": "1,2,-3"}, "negative"),
        ({"rgb_bands": "1,2,99"}, "must be 0-"),
        ({"rgb_nm": "650,560"}, "exactly three"),
        ({"rgb_nm": "x,y,z"}, "numbers"),
        ({"rgb_nm": "0,560,470"}, "wavelengths"),
        ({"rgb_bands": "1,2,3", "rgb_nm": "650,560,470"}, "not both"),
        ({"rgb_bands": "1,2,3", "gamma": "0.1"}, "gamma"),
        ({"rgb_bands": "1,2,3", "gamma": "5"}, "gamma"),
    ],
)
def test_http_bad_rgb_parameters_are_400s_with_a_reason(client, nc, extra, message):
    path, params = _url(nc, **extra)
    r = client.get(path, params=params)
    assert r.status_code == 400, r.text
    assert message in r.json()["detail"]


def test_http_without_rgb_parameters_a_tile_is_still_grey(client, nc):
    path, params = _url(nc, bidx=5)
    a = _pixels(client.get(path, params=params).content)
    op = a[..., 3] > 0
    assert op.any() and (a[..., 0][op] == a[..., 2][op]).all()
