# Formal V2 sandbox image. NOT BUILT YET: DuckDB needs a download the user has
# not approved. After building, pin the image ID in the run configuration.
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
COPY requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir --no-deps --only-binary=:all: -r /tmp/requirements.lock \
    && rm /tmp/requirements.lock
USER 65534:65534
WORKDIR /tmp
CMD ["python3"]
