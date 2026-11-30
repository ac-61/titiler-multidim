# syntax=docker/dockerfile:1
#
# titiler-multidim as a server image (MMGIS's "titiler-xarray" adjacent server).
# Build context: the root of this repository. Dependencies come from uv.lock.
#
#   docker build -t titiler-multidim .
#   docker run --rm -p 8885:8885 -v /path/to/MMGIS/Missions:/Missions titiler-multidim
#
# One uvicorn worker on purpose: the /netcdf routes keep an in-process cache of
# opened files (NETCDF_TILER_CACHE_SIZE), and each extra worker would hold its own
# copy of every open scene. Run more containers to scale.
#
# For the Lambda image see infrastructure/aws/lambda/Dockerfile.

ARG PYTHON_VERSION=3.14

# uv, used only to build the environment
FROM ghcr.io/astral-sh/uv:0.13.8 AS uv

FROM python:${PYTHON_VERSION}-slim AS builder

ARG PYTHON_VERSION
COPY --from=uv /uv /uvx /usr/local/bin/

# UV_PYTHON_DOWNLOADS=never: use the image's own interpreter, so the venv is
# valid in the runtime stage, which is the same base image.
ENV UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON=${PYTHON_VERSION} \
    UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1

WORKDIR /build

# Dependencies first, so they are cached until the lockfile changes
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --no-install-project --extra server

# Then the package itself. --no-editable: the runtime stage copies only /opt/venv,
# so an editable install pointing back at /build would not import.
COPY src ./src
RUN uv sync --locked --no-dev --no-editable --extra server


FROM python:${PYTHON_VERSION}-slim

LABEL org.opencontainers.image.title="titiler-multidim" \
      org.opencontainers.image.description="NetCDF/Zarr tile server (titiler-multidim) for MMGIS" \
      org.opencontainers.image.licenses="MIT"

# libexpat1: the GDAL bundled in the rasterio wheel links it and the slim image has none
RUN apt-get update \
    && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*

# A home directory so a mounted ~/.netrc (Earthdata login) is found
RUN useradd --system --create-home --uid 65532 --shell /usr/sbin/nologin nonroot

COPY --from=builder /opt/venv /opt/venv

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8885

WORKDIR /app
USER nonroot
EXPOSE 8885

# exec: uvicorn becomes PID 1 and receives the SIGTERM from `docker stop`
CMD ["sh", "-c", "exec uvicorn titiler.multidim.main:app --host ${HOST} --port ${PORT}"]
