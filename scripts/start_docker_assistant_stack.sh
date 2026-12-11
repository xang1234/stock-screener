#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRY_RUN=false

source "$ROOT_DIR/scripts/lib/hermes_common.sh"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/start_docker_assistant_stack.sh [--dry-run] [ENV_FILE]

Defaults:
  ENV_FILE=.env.docker

What it does:
  - loads Docker env values from ENV_FILE
  - writes data/hermes/config.yaml for Docker MCP access
  - writes data/hermes/.env with the resolved Hermes inference provider
  - starts postgres, redis, backend, frontend, and hermes via Docker Compose
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi

if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=true
  shift
fi

ENV_FILE="${1:-$ROOT_DIR/.env.docker}"
if [[ ! -f "$ENV_FILE" ]]; then
  cat >&2 <<EOF
Missing env file: $ENV_FILE

Create one first, for example:
  cp $ROOT_DIR/.env.docker.example $ROOT_DIR/.env.docker
EOF
  exit 1
fi

load_env_file "$ENV_FILE"

: "${SERVER_AUTH_PASSWORD:?Set SERVER_AUTH_PASSWORD in $ENV_FILE}"
: "${MCP_API_KEY:?Set MCP_API_KEY in $ENV_FILE so Hermes can call /mcp without sharing SERVER_AUTH_PASSWORD}"

if ! has_provider_credentials; then
  cat >&2 <<EOF
Set at least one Hermes inference key in $ENV_FILE before starting the assistant stack.

Supported Docker-first options:
  - MINIMAX_API_KEY
  - ZAI_API_KEY or GLM_API_KEY
  - OPENROUTER_API_KEY
  - OPENAI_API_KEY together with OPENAI_BASE_URL for a custom OpenAI-compatible endpoint
EOF
  exit 1
fi

if [[ -n "${OPENAI_API_KEY:-}" && -z "${OPENAI_BASE_URL:-}" ]]; then
  echo "OPENAI_BASE_URL must be set when OPENAI_API_KEY is provided in $ENV_FILE." >&2
  exit 1
fi

if [[ -n "${HERMES_API_BASE:-}" && "${HERMES_API_BASE}" != "http://hermes:8642/v1" ]]; then
  cat >&2 <<EOF
HERMES_API_BASE in $ENV_FILE must be http://hermes:8642/v1 for Docker assistant runs.
Current value: ${HERMES_API_BASE}
EOF
  exit 1
fi

HERMES_PROVIDER_VALUE="$(resolve_hermes_provider)"
HERMES_DEFAULT_MODEL_VALUE="$(resolve_hermes_model "$HERMES_PROVIDER_VALUE")"

validate_provider_credentials "$HERMES_PROVIDER_VALUE"

# Keys and base URLs reach Hermes only through the compose environment, so a
# changed key takes effect on the next `docker compose up` (#839). Hermes loads
# this file over that environment, so it holds only what this script works out.
render_hermes_env() {
  printf 'HERMES_INFERENCE_PROVIDER=%s\n' "$HERMES_PROVIDER_VALUE"
}

export HERMES_PLATFORM="${HERMES_PLATFORM:-linux/amd64}"
export HERMES_UID="${HERMES_UID:-$(id -u)}"
export HERMES_GID="${HERMES_GID:-$(id -g)}"
HERMES_DATA_DIR="${HERMES_DATA_DIR:-$ROOT_DIR/data/hermes}"
if [[ "$HERMES_DATA_DIR" != /* ]]; then
  HERMES_DATA_DIR="$ROOT_DIR/$HERMES_DATA_DIR"
fi
export HERMES_DATA_DIR
COMPOSE_CMD=(
  docker compose
  --env-file "$ENV_FILE"
  --profile assistant
  up --build -d
  postgres redis backend frontend hermes
)

if [[ "$DRY_RUN" == "true" ]]; then
  echo "Using env file: $ENV_FILE"
  echo "Using Hermes platform: $HERMES_PLATFORM"
  echo "Using Hermes provider/model: ${HERMES_PROVIDER_VALUE}/${HERMES_DEFAULT_MODEL_VALUE}"
  echo "Using Hermes uid/gid: ${HERMES_UID}:${HERMES_GID}"
  printf 'Would run:'
  printf ' %q' "${COMPOSE_CMD[@]}"
  printf '\n'
  exit 0
fi

mkdir -p "$HERMES_DATA_DIR"
write_hermes_config "$HERMES_DATA_DIR/config.yaml" \
  "$HERMES_PROVIDER_VALUE" "$HERMES_DEFAULT_MODEL_VALUE" \
  "http://backend:8000/mcp/" /opt/external-skills \
  "$MCP_API_KEY" "${HERMES_WEB_BACKEND:-}"
render_hermes_env > "$HERMES_DATA_DIR/.env"
chmod 600 "$HERMES_DATA_DIR/.env"

echo "Prepared ${HERMES_DATA_DIR}/config.yaml and ${HERMES_DATA_DIR}/.env"
echo "Using env file: $ENV_FILE"
echo "Using Hermes platform: $HERMES_PLATFORM"
echo "Using Hermes provider/model: ${HERMES_PROVIDER_VALUE}/${HERMES_DEFAULT_MODEL_VALUE}"
echo "Using Hermes uid/gid: ${HERMES_UID}:${HERMES_GID}"

"${COMPOSE_CMD[@]}"

cat <<EOF

Assistant stack started.

Open:
  http://localhost/chatbot

Check health:
  docker compose --env-file "$ENV_FILE" --profile assistant ps
  docker compose --env-file "$ENV_FILE" --profile assistant logs -f backend hermes frontend
EOF
