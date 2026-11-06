"""Once-per-file tiler cache and signed-URL helpers (no network)."""
import threading
import time

import pytest

from titiler.multidim import netcdf_router
from titiler.multidim.netcdf_tiler import (
    SIGNED_URL_FALLBACK_SECONDS,
    SIGNED_URL_MARGIN_SECONDS,
    NetCDFTiler,
    _signed_url_expiry,
)


class FakeTiler:
    built = 0

    def __init__(self, filepath):
        type(self).built += 1
        self.filepath = filepath
        self.stale = False
        time.sleep(0.2)

    def is_stale(self):
        return self.stale


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch):
    FakeTiler.built = 0
    monkeypatch.setattr(netcdf_router, "NetCDFTiler", FakeTiler)
    netcdf_router._tilers.clear()
    netcdf_router._building.clear()
    yield
    netcdf_router._tilers.clear()
    netcdf_router._building.clear()


def _burst(path, n=9):
    out, errors = [], []

    def go():
        try:
            out.append(netcdf_router.get_netcdf_tiler(path))
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=go) for _ in range(n)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return out, errors


def test_simultaneous_requests_for_one_file_build_it_once():
    out, errors = _burst("s3://b/a.nc")
    assert not errors
    assert FakeTiler.built == 1
    assert len({id(t) for t in out}) == 1


def test_different_files_build_independently():
    _burst("s3://b/a.nc", 3)
    _burst("s3://b/b.nc", 3)
    assert FakeTiler.built == 2


def test_cached_tiler_is_reused():
    a = netcdf_router.get_netcdf_tiler("s3://b/a.nc")
    assert netcdf_router.get_netcdf_tiler("s3://b/a.nc") is a
    assert FakeTiler.built == 1


def test_failed_build_reaches_every_waiter_and_is_not_cached(monkeypatch):
    calls = {"n": 0}

    class Flaky(FakeTiler):
        def __init__(self, filepath):
            calls["n"] += 1
            time.sleep(0.2)
            if calls["n"] == 1:
                raise RuntimeError("boom")
            super().__init__(filepath)

    monkeypatch.setattr(netcdf_router, "NetCDFTiler", Flaky)
    out, errors = _burst("s3://b/a.nc")
    assert len(errors) == 9 and not out
    assert calls["n"] == 1
    assert "s3://b/a.nc" not in netcdf_router._tilers
    assert netcdf_router._building == {}
    assert netcdf_router.get_netcdf_tiler("s3://b/a.nc").filepath == "s3://b/a.nc"  # retry works


def test_stale_tiler_is_rebuilt_once_for_a_burst():
    a = netcdf_router.get_netcdf_tiler("s3://b/a.nc")
    a.stale = True
    out, _ = _burst("s3://b/a.nc")
    assert FakeTiler.built == 2
    assert all(t is not a for t in out)
    assert len({id(t) for t in out}) == 1


def test_oldest_entry_is_evicted_over_the_limit(monkeypatch):
    monkeypatch.setattr(netcdf_router, "_TILER_CACHE_SIZE", 2)
    for name in ("a", "b", "c"):
        netcdf_router.get_netcdf_tiler(f"s3://b/{name}.nc")
    assert list(netcdf_router._tilers) == ["s3://b/b.nc", "s3://b/c.nc"]


def test_signed_url_expiry_formats():
    assert _signed_url_expiry("https://cdn/x?Expires=1793231263&Signature=s", 0) == 1793231263
    s3 = "https://b.s3.amazonaws.com/x?X-Amz-Date=20260101T000000Z&X-Amz-Expires=3600"
    assert _signed_url_expiry(s3, 0) == 1767225600 + 3600
    assert _signed_url_expiry("https://cdn/x", 1000) == 1000 + SIGNED_URL_FALLBACK_SECONDS
    assert _signed_url_expiry("https://cdn/x?Expires=notanumber", 1000) == 1000 + SIGNED_URL_FALLBACK_SECONDS


def test_is_stale_uses_the_margin():
    t = NetCDFTiler.__new__(NetCDFTiler)
    t.expires_at = None
    assert not t.is_stale()
    t.expires_at = time.time() + SIGNED_URL_MARGIN_SECONDS + 60
    assert not t.is_stale()
    t.expires_at = time.time() + SIGNED_URL_MARGIN_SECONDS - 60
    assert t.is_stale()
