# shellcheck shell=bash
# Helpers shared by run_local_hermes_gateway.sh and start_docker_assistant_stack.sh.
# Source this file; it only defines functions.

load_env_file() {
  local file_path="$1"
  [[ -f "$file_path" ]] || return 0
  while IFS= read -r raw_line || [[ -n "$raw_line" ]]; do
    local line="$raw_line"
    line="${line#"${line%%[![:space:]]*}"}"
    [[ -z "$line" || "${line:0:1}" == "#" ]] && continue
    [[ "$line" == *=* ]] || continue

    local key="${line%%=*}"
    local value="${line#*=}"
    key="${key%"${key##*[![:space:]]}"}"
    if [[ "$value" =~ ^\"(.*)\"$ || "$value" =~ ^\'(.*)\'$ ]]; then
      value="${BASH_REMATCH[1]}"
    fi
    export "$key=$value"
  done < "$file_path"
}

resolve_hermes_provider() {
  if [[ -n "${HERMES_INFERENCE_PROVIDER:-}" ]]; then
    printf '%s' "${HERMES_INFERENCE_PROVIDER}"
  elif [[ -n "${MINIMAX_API_KEY:-}" ]]; then
    printf '%s' "minimax"
  elif [[ -n "${GLM_API_KEY:-}" || -n "${ZAI_API_KEY:-}" || -n "${Z_AI_API_KEY:-}" ]]; then
    printf '%s' "zai"
  elif [[ -n "${OPENROUTER_API_KEY:-}" ]]; then
    printf '%s' "openrouter"
  elif [[ -n "${OPENAI_API_KEY:-}" || -n "${OPENAI_BASE_URL:-}" ]]; then
    printf '%s' "custom"
  else
    printf '%s' "auto"
  fi
}

resolve_hermes_model() {
  if [[ -n "${HERMES_DEFAULT_MODEL:-}" ]]; then
    printf '%s' "${HERMES_DEFAULT_MODEL}"
    return
  fi
  case "$1" in
    zai) printf '%s' "glm-4.5-flash" ;;
    openrouter) printf '%s' "anthropic/claude-sonnet-4" ;;
    custom) printf '%s' "gpt-4o-mini" ;;
    *) printf '%s' "MiniMax-M2.7" ;;
  esac
}

# True when any provider key is set. OPENAI_API_KEY counts only with OPENAI_BASE_URL.
has_provider_credentials() {
  [[ -n "${OPENROUTER_API_KEY:-}" || -n "${MINIMAX_API_KEY:-}" || -n "${GLM_API_KEY:-}" \
    || -n "${ZAI_API_KEY:-}" || -n "${Z_AI_API_KEY:-}" ]] \
    || [[ -n "${OPENAI_API_KEY:-}" && -n "${OPENAI_BASE_URL:-}" ]]
}

# Exits the calling script when the chosen provider has no matching key.
validate_provider_credentials() {
  local provider="$1"
  case "$provider" in
    minimax)
      [[ -n "${MINIMAX_API_KEY:-}" ]] || {
        echo "MINIMAX_API_KEY is required when HERMES_INFERENCE_PROVIDER=minimax." >&2
        exit 1
      }
      ;;
    zai)
      [[ -n "${GLM_API_KEY:-}" || -n "${ZAI_API_KEY:-}" || -n "${Z_AI_API_KEY:-}" ]] || {
        echo "GLM_API_KEY, ZAI_API_KEY, or Z_AI_API_KEY is required when HERMES_INFERENCE_PROVIDER=zai." >&2
        exit 1
      }
      ;;
    openrouter)
      [[ -n "${OPENROUTER_API_KEY:-}" ]] || {
        echo "OPENROUTER_API_KEY is required when HERMES_INFERENCE_PROVIDER=openrouter." >&2
        exit 1
      }
      ;;
    custom)
      [[ -n "${OPENAI_API_KEY:-}" && -n "${OPENAI_BASE_URL:-}" ]] || {
        echo "OPENAI_API_KEY and OPENAI_BASE_URL are required when HERMES_INFERENCE_PROVIDER=custom." >&2
        exit 1
      }
      ;;
    auto)
      ;;
    *)
      echo "Invalid HERMES_INFERENCE_PROVIDER: ${provider}. Allowed values: minimax|zai|openrouter|custom|auto." >&2
      exit 1
      ;;
  esac
}

yaml_escape() {
  local escaped="${1//\\/\\\\}"
  escaped="${escaped//\"/\\\"}"
  escaped="${escaped//$'\n'/\\n}"
  printf '%s' "$escaped"
}

# render_hermes_config PROVIDER MODEL MCP_URL SKILLS_DIR MCP_API_KEY WEB_BACKEND
# An empty MCP_API_KEY omits the headers block; an empty WEB_BACKEND omits web:.
# scripts/run_docker_assistant_compose_smoke.sh greps these lines exactly.
render_hermes_config() {
  local provider="$1" model="$2" mcp_url="$3" skills_dir="$4" mcp_api_key="$5" web_backend="$6"
  cat <<EOF
model:
  provider: ${provider}
  default: ${model}

platform_toolsets:
  api_server: [web, skills, mcp-stockscreen_market]

mcp_servers:
  stockscreen_market:
    url: "${mcp_url}"
EOF
  if [[ -n "$mcp_api_key" ]]; then
    printf '    headers:\n      Authorization: "Bearer %s"\n' "$(yaml_escape "$mcp_api_key")"
  fi
  cat <<EOF
    tools:
      prompts: false
      resources: true

skills:
  external_dirs:
    - ${skills_dir}
EOF
  if [[ -n "$web_backend" ]]; then
    printf '\nweb:\n  backend: "%s"\n' "$(yaml_escape "$web_backend")"
  fi
}

# write_hermes_config TARGET_PATH PROVIDER MODEL MCP_URL SKILLS_DIR MCP_API_KEY WEB_BACKEND
# Renders atomically via a mode-600 sibling temp file so a live Hermes process never sees a partial file.
write_hermes_config() {
  local target_path="$1"
  shift
  local tmp_file
  tmp_file="$(mktemp "${target_path}.XXXXXX")"
  if ! (
    chmod 600 "$tmp_file"
    render_hermes_config "$@" > "$tmp_file"
  ); then
    rm -f "$tmp_file"
    return 1
  fi
  mv -f "$tmp_file" "$target_path"
}
