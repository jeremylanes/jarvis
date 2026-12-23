FROM python:3.14-slim-trixie

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT="/venv" \
    PATH="/venv/bin:$PATH" \
    PYTHONPATH="/app/src" \
    HOME="/home/jarvis" \
    USER="jarvis"

# System packages: audio (PortAudio/ALSA/PulseAudio/ffmpeg), Qt6/PySide6 (offscreen + X11/XWayland HUD), utilities
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libportaudio2 \
        libasound2-plugins \
        libsndfile1 \
        pulseaudio-utils \
        ffmpeg \
        libegl1 \
        libgl1 \
        libglib2.0-0 \
        libxkbcommon-x11-0 \
        libxcb-cursor0 \
        libxcb-icccm4 \
        libxcb-image0 \
        libxcb-keysyms1 \
        libxcb-randr0 \
        libxcb-render-util0 \
        libxcb-shape0 \
        libxcb-xfixes0 \
        libxcb-xinerama0 \
        libdbus-1-3 \
        libfontconfig1 \
        libfreetype6 \
        curl \
        libnotify-bin \
    && rm -rf /var/lib/apt/lists/*

# Install uv binary from official Astral image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Create virtual environment and install project dependencies with CPU-only PyTorch
COPY pyproject.toml /tmp/pyproject.toml
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /venv \
    && UV_HTTP_TIMEOUT=120 UV_CONCURRENT_DOWNLOADS=4 \
        uv pip install --python /venv/bin/python --torch-backend=cpu -r /tmp/pyproject.toml \
    && rm -f /tmp/pyproject.toml

# Configure ALSA to bridge through host PulseAudio/PipeWire
COPY compose/jarvis/asound.conf /etc/asound.conf

# Install container entrypoint and start scripts
COPY compose/jarvis/entrypoint /entrypoint
COPY compose/jarvis/start /start
RUN sed -i 's/\r$//g' /entrypoint /start \
    && chmod +x /entrypoint /start

# Pre-create writable home directories for arbitrary HOST_UID:HOST_GID
RUN mkdir -p /home/jarvis/.jarvis /home/jarvis/.cache/whisper \
    && chmod -R 0777 /home/jarvis

WORKDIR /app

ENTRYPOINT ["/entrypoint"]
CMD ["/start"]
