#!/usr/bin/env bash

# Resolve project root directory and switch to it
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT" || exit 1

# Export host user, display, and runtime directory for Docker Compose
export HOST_UID="$(id -u)"
export HOST_GID="$(id -g)"
export DISPLAY="${DISPLAY:-:0}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"

# Configuration paths
ENV_EXAMPLE="./src/.env.example"
ENV_FILE="./src/.env"
COMPOSE_FILE="docker-compose.yml"

if [[ ! -f "$COMPOSE_FILE" ]]; then
    echo "Error: Docker Compose file not found: $COMPOSE_FILE" >&2
    exit 1
fi

build_compose_args() {
    COMPOSE_ARGS=(-f "$COMPOSE_FILE")
    # Support optional override file (git-claw compatibility)
    if [[ -f "docker-compose.override.yml" ]]; then
        COMPOSE_ARGS+=(-f "docker-compose.override.yml")
    fi
    if [[ -f "$ENV_FILE" ]]; then
        COMPOSE_ARGS+=(--env-file "$ENV_FILE")
    fi
}

ensure_host_dirs() {
    # Pre-create host directories so Docker bind mounts never create root-owned dirs
    mkdir -p "$HOME/.jarvis"
}

sync_env_file() {
    if [[ ! -f "$ENV_EXAMPLE" ]]; then
        echo "Error: template file '$ENV_EXAMPLE' not found." >&2
        return 1
    fi

    if [[ ! -f "$ENV_FILE" ]]; then
        cp "$ENV_EXAMPLE" "$ENV_FILE"
        chmod 600 "$ENV_FILE"
        echo "Created '$ENV_FILE' from '$ENV_EXAMPLE'."
        build_compose_args
        return 0
    fi

    python3 - "$ENV_EXAMPLE" "$ENV_FILE" <<'PYEOF'
import pathlib, re, sys

example_path = pathlib.Path(sys.argv[1])
env_path = pathlib.Path(sys.argv[2])
key_re = re.compile(r"^\s*#?\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")

existing_text = env_path.read_text(encoding="utf-8", errors="replace")
existing_keys = {
    m.group(1)
    for line in existing_text.splitlines()
    if (m := key_re.match(line))
}

missing_lines = []
for line in example_path.read_text(encoding="utf-8", errors="replace").splitlines():
    match = key_re.match(line)
    if match and match.group(1) not in existing_keys:
        missing_lines.append(line)
        existing_keys.add(match.group(1))

if not missing_lines:
    print(f"'{env_path}' is already up to date with '{example_path}'.")
else:
    prefix = "" if (not existing_text or existing_text.endswith("\n")) else "\n"
    block = f"{prefix}\n# Added automatically from {example_path}\n" + "\n".join(missing_lines) + "\n"
    with env_path.open("a", encoding="utf-8") as handle:
        handle.write(block)
    print(f"Completed '{env_path}' with {len(missing_lines)} missing entry(ies) from '{example_path}'.")
PYEOF
    build_compose_args
}

is_service_running() {
    local service="$1"
    local running
    running="$(docker compose "${COMPOSE_ARGS[@]}" ps --services --filter "status=running" 2>/dev/null || true)"
    grep -Fxq "$service" <<< "$running"
}

build_compose_args
