# Formal V2 sandbox image, linux/arm64. The built image ID is pinned in
# runner.FORMAL_IMAGE_ID.
#   docker build --platform linux/arm64 -t maeda-v2-sandbox:1 maeda_v2/sandbox
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
COPY requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir --no-deps --only-binary=:all: --require-hashes -r /tmp/requirements.lock \
    && rm /tmp/requirements.lock
USER 65534:65534
WORKDIR /tmp
CMD ["python3"]
