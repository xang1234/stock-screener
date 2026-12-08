#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HERMES_HOME_DIR="${HERMES_HOME:-$ROOT_DIR/data/hermes}"

source "$ROOT_DIR/scripts/lib/hermes_common.sh"

load_env_file "$ROOT_DIR/.env"
load_env_file "$ROOT_DIR/backend/.env"

# Hermes authenticates to /mcp with the scoped MCP_API_KEY, never SERVER_AUTH_PASSWORD.
if [[ -z "${MCP_API_KEY:-}" ]]; then
  case "$(printf '%s' "${SERVER_AUTH_ENABLED:-true}" | tr '[:upper:]' '[:lower:]')" in
    false|0|no|off)
      ;;
    *)
      echo "Set MCP_API_KEY in .env or backend/.env so Hermes can call /mcp without sharing SERVER_AUTH_PASSWORD." >&2
      exit 1
      ;;
  esac
fi

if [[ -n "${OPENAI_API_KEY:-}" && -z "${OPENAI_BASE_URL:-}" ]]; then
  echo "OPENAI_BASE_URL must be set when OPENAI_API_KEY is provided." >&2
  exit 1
fi

mkdir -p \
  "$HERMES_HOME_DIR/cron" \
  "$HERMES_HOME_DIR/hooks" \
  "$HERMES_HOME_DIR/logs" \
  "$HERMES_HOME_DIR/memories" \
  "$HERMES_HOME_DIR/sessions" \
  "$HERMES_HOME_DIR/skills"

export HERMES_HOME="$HERMES_HOME_DIR"
export API_SERVER_ENABLED="${API_SERVER_ENABLED:-true}"
export API_SERVER_HOST="${API_SERVER_HOST:-127.0.0.1}"
export API_SERVER_PORT="${API_SERVER_PORT:-8642}"
if [[ -n "${HERMES_API_KEY:-}" ]]; then
  export API_SERVER_KEY="${API_SERVER_KEY:-$HERMES_API_KEY}"
fi

HERMES_PROVIDER_VALUE="$(resolve_hermes_provider)"
HERMES_DEFAULT_MODEL_VALUE="$(resolve_hermes_model "$HERMES_PROVIDER_VALUE")"
if ! has_provider_credentials; then
  echo "Set at least one Hermes inference key before starting Hermes locally." >&2
  exit 1
fi
validate_provider_credentials "$HERMES_PROVIDER_VALUE"

render_hermes_config "$HERMES_PROVIDER_VALUE" "$HERMES_DEFAULT_MODEL_VALUE" \
  "http://127.0.0.1:8000/mcp/" "$ROOT_DIR/integrations/hermes/skills" \
  "${MCP_API_KEY:-}" "${HERMES_WEB_BACKEND:-}" > "$HERMES_HOME_DIR/config.yaml"
chmod 600 "$HERMES_HOME_DIR/config.yaml"

echo "Starting Hermes with HERMES_HOME=$HERMES_HOME_DIR on http://${API_SERVER_HOST}:${API_SERVER_PORT}/v1 using ${HERMES_PROVIDER_VALUE}/${HERMES_DEFAULT_MODEL_VALUE}"
exec hermes gateway
