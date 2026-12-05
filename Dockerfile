# syntax=docker/dockerfile:1
FROM nvcr.io/nvidia/pytorch:26.08-py3

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# uv is not part of the NGC image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# Kept outside the repo (/workspaces/... at runtime) so the devcontainer's bind mount
# of the source tree never shadows the venv baked in at build time.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    PATH="/opt/venv/bin:${PATH}"

# Works around a packaging bug in this NGC tag: torch/lib/libtorch_nvshmem.so needs a
# symbol that the default library search order fails to resolve against the system
# libnvshmem (apt package), even though a compatible copy exists on disk. Forcing it
# via LD_PRELOAD (the /usr/local/cuda symlink survives point-release bumps of the image's
# CUDA install) makes `import torch` and torch.cuda.is_available() work again. Reproduced
# with plain system python too, so this is not specific to the venv below.
ENV LD_PRELOAD=/usr/local/cuda/targets/x86_64-linux/lib/libnvshmem_host.so.3

WORKDIR /opt/build
COPY pyproject.toml uv.lock ./

# torch in this image is NVIDIA's own build, matched to the container's CUDA/cuDNN/driver
# stack. --system-site-packages lets the venv see it, and --no-install-package keeps uv
# from shadowing it with a generic PyPI wheel.

RUN uv venv --system-site-packages "${UV_PROJECT_ENVIRONMENT}" \
    && uv sync --frozen --no-install-package torch

WORKDIR /workspaces
CMD ["bash"]
