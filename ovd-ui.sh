#!/usr/bin/env bash
# Service launcher for OpenVividDub Studio Web UI (start | stop | restart | status | logs).
# Confines PID files, logs, and runtime caches inside the project directory.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST="${OVD_UI_HOST:-127.0.0.1}"
PORT="${OVD_UI_PORT:-8765}"
WORK_DIR="${OVD_WORK_DIR:-}"
OPEN_BROWSER=0
REBUILD_WEB=0
FOLLOW_LOGS=0

RUN_DIR="$ROOT/.cache/run"
LOG_DIR="$ROOT/.cache/logs"
PID_FILE="$RUN_DIR/ovd-ui.pid"
LOG_FILE="$LOG_DIR/ovd-ui.log"

usage() {
  cat <<'EOF'
Usage: ./ovd-ui.sh <command> [options]

Commands:
  start      Start OpenVividDub Studio in the background
  stop       Gracefully stop OpenVividDub Studio
  restart    Restart OpenVividDub Studio (stop then start)
  status     Show running status, PID, URL, and log path
  logs       Print recent logs (pass -f / --follow to stream)

Options:
  --host <addr>      Bind host (default: 127.0.0.1 or $OVD_UI_HOST)
  -p, --port <port>  Bind port (default: 8765 or $OVD_UI_PORT)
  --work-dir <dir>   Override workspace directory (default: ./work)
  --open             Automatically open the Web UI in default browser after start
  --build            Rebuild web/dist frontend bundle before start/restart
  -f, --follow       Stream logs continuously (for `logs` command)
  -h, --help         Show this help message
EOF
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

CMD="$1"
shift

case "$CMD" in
  -h|--help|help)
    usage
    exit 0
    ;;
  start|stop|restart|status|logs)
    ;;
  *)
    echo "Unknown command: $CMD" >&2
    usage >&2
    exit 2
    ;;
esac

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      HOST="${2:?Missing value for --host}"
      shift 2
      ;;
    -p|--port)
      PORT="${2:?Missing value for --port}"
      shift 2
      ;;
    --work-dir)
      WORK_DIR="${2:?Missing value for --work-dir}"
      shift 2
      ;;
    --open)
      OPEN_BROWSER=1
      shift
      ;;
    --build)
      REBUILD_WEB=1
      shift
      ;;
    -f|--follow)
      FOLLOW_LOGS=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

URL="http://${HOST}:${PORT}"

is_pid_running() {
  local pid="$1"
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null
}

is_ovd_pid() {
  local pid="$1"
  local cmdline
  cmdline="$(ps -p "$pid" -o command= 2>/dev/null || true)"
  [[ "$cmdline" == *"ovd"* || "$cmdline" == *"open_vivid_dub"* ]]
}

read_pid_file() {
  if [[ -f "$PID_FILE" ]]; then
    tr -d '[:space:]' < "$PID_FILE"
  fi
}

find_port_ovd_pids() {
  if ! command -v lsof >/dev/null 2>&1; then
    return 0
  fi
  local pids
  pids="$(lsof -nP -iTCP:"$PORT" -sTCP:LISTEN -t 2>/dev/null || true)"
  for pid in $pids; do
    if is_ovd_pid "$pid"; then
      echo "$pid"
    fi
  done
}

find_running_pid() {
  local pid
  pid="$(read_pid_file || true)"
  if [[ -n "$pid" ]] && is_pid_running "$pid" && is_ovd_pid "$pid"; then
    echo "$pid"
    return 0
  fi
  local port_pids
  port_pids="$(find_port_ovd_pids || true)"
  if [[ -n "$port_pids" ]]; then
    echo "$port_pids" | head -n 1
    return 0
  fi
  return 1
}

check_health() {
  curl -fsS --max-time 2 "${URL}/api/system/info" >/dev/null 2>&1
}

build_frontend_if_needed() {
  if [[ "$REBUILD_WEB" -eq 1 || ! -f "$ROOT/web/dist/index.html" ]]; then
    if [[ ! -d "$ROOT/web" ]]; then
      echo "Error: web/ directory not found." >&2
      return 1
    fi
    if ! command -v pnpm >/dev/null 2>&1; then
      echo "Error: web/dist is missing and pnpm is not installed." >&2
      echo "Install pnpm and run: cd web && pnpm install && pnpm build" >&2
      return 1
    fi
    echo "Building frontend bundle (web/dist)..."
    (
      cd "$ROOT/web"
      if [[ ! -d node_modules ]]; then
        pnpm install --store-dir "$ROOT/.cache/pnpm-store"
      fi
      pnpm build
    )
  fi
}

LAUNCHED_PID=""

launch_ovd_ui() {
  local extra_args=(ui --host "$HOST" --port "$PORT" --no-open)
  if [[ -n "$WORK_DIR" ]]; then
    extra_args+=(--work-dir "$WORK_DIR")
  fi

  if [[ -x "$ROOT/ovd-run.sh" ]]; then
    nohup "$ROOT/ovd-run.sh" "${extra_args[@]}" >>"$LOG_FILE" 2>&1 < /dev/null &
  elif [[ -x "$ROOT/.venv/bin/ovd" ]]; then
    nohup "$ROOT/.venv/bin/ovd" "${extra_args[@]}" >>"$LOG_FILE" 2>&1 < /dev/null &
  else
    nohup uv run ovd "${extra_args[@]}" >>"$LOG_FILE" 2>&1 < /dev/null &
  fi
  LAUNCHED_PID="$!"
}

do_start() {
  mkdir -p "$RUN_DIR" "$LOG_DIR"

  local existing_pid
  if existing_pid="$(find_running_pid)"; then
    echo "OpenVividDub Studio is already running (PID: $existing_pid) at $URL"
    if [[ "$OPEN_BROWSER" -eq 1 ]] && command -v open >/dev/null 2>&1; then
      open "$URL"
    fi
    return 0
  fi

  # Warn if another non-OVD process occupies the port
  if command -v lsof >/dev/null 2>&1; then
    local busy_pid
    busy_pid="$(lsof -nP -iTCP:"$PORT" -sTCP:LISTEN -t 2>/dev/null | head -n 1 || true)"
    if [[ -n "$busy_pid" ]]; then
      echo "Error: Port $PORT is already in use by another process (PID: $busy_pid)." >&2
      ps -p "$busy_pid" -o pid=,command= >&2 || true
      echo "Use --port <other_port> or stop that process first." >&2
      return 1
    fi
  fi

  build_frontend_if_needed

  rm -f "$PID_FILE"
  printf "\n=== [%s] Starting OpenVividDub Studio on %s ===\n" "$(date '+%Y-%m-%d %H:%M:%S')" "$URL" >>"$LOG_FILE"

  launch_ovd_ui
  local pid="$LAUNCHED_PID"
  echo "$pid" >"$PID_FILE"

  local waited=0
  local max_wait=40 # 40 * 0.25s = 10s
  while [[ $waited -lt $max_wait ]]; do
    if ! is_pid_running "$pid"; then
      echo "Error: OpenVividDub Studio failed to start. Recent logs:" >&2
      tail -n 25 "$LOG_FILE" >&2 || true
      rm -f "$PID_FILE"
      return 1
    fi
    if check_health; then
      echo "OpenVividDub Studio started (PID: $pid)"
      echo "  URL:  $URL"
      echo "  Logs: $LOG_FILE"
      if [[ "$OPEN_BROWSER" -eq 1 ]] && command -v open >/dev/null 2>&1; then
        open "$URL"
      fi
      return 0
    fi
    sleep 0.25
    waited=$((waited + 1))
  done

  echo "Warning: Process (PID: $pid) started, but health check timed out on $URL." >&2
  echo "Inspect logs with: ./ovd-ui.sh logs" >&2
  return 1
}

do_stop() {
  local targets=()
  local pid_from_file
  pid_from_file="$(read_pid_file || true)"
  if [[ -n "$pid_from_file" ]] && is_pid_running "$pid_from_file" && is_ovd_pid "$pid_from_file"; then
    targets+=("$pid_from_file")
  fi

  local port_pid
  while IFS= read -r port_pid; do
    [[ -z "$port_pid" ]] && continue
    local already=0
    for existing in "${targets[@]:-}"; do
      [[ "$existing" == "$port_pid" ]] && already=1
    done
    [[ "$already" -eq 0 ]] && targets+=("$port_pid")
  done < <(find_port_ovd_pids)

  if [[ ${#targets[@]} -eq 0 ]]; then
    rm -f "$PID_FILE"
    echo "OpenVividDub Studio is not running."
    return 0
  fi

  for pid in "${targets[@]}"; do
    echo "Stopping OpenVividDub Studio (PID: $pid)..."
    kill -TERM "$pid" 2>/dev/null || true
  done

  local waited=0
  local max_wait=25 # 25 * 0.2s = 5s
  while [[ $waited -lt $max_wait ]]; do
    local still_alive=0
    for pid in "${targets[@]}"; do
      if is_pid_running "$pid"; then
        still_alive=1
        break
      fi
    done
    [[ "$still_alive" -eq 0 ]] && break
    sleep 0.2
    waited=$((waited + 1))
  done

  for pid in "${targets[@]}"; do
    if is_pid_running "$pid"; then
      echo "Force killing unresponsive process (PID: $pid)..."
      kill -KILL "$pid" 2>/dev/null || true
    fi
  done

  rm -f "$PID_FILE"
  echo "OpenVividDub Studio stopped."
}

do_status() {
  local pid
  if pid="$(find_running_pid)"; then
    local health="starting/unhealthy"
    if check_health; then
      health="healthy"
    fi
    echo "OpenVividDub Studio: RUNNING ($health)"
    echo "  PID:  $pid"
    echo "  URL:  $URL"
    echo "  Logs: $LOG_FILE"
    return 0
  fi
  echo "OpenVividDub Studio: STOPPED"
  return 1
}

do_logs() {
  if [[ ! -f "$LOG_FILE" ]]; then
    echo "No log file yet at $LOG_FILE"
    return 0
  fi
  if [[ "$FOLLOW_LOGS" -eq 1 ]]; then
    tail -n 60 -f "$LOG_FILE"
  else
    tail -n 80 "$LOG_FILE"
  fi
}

case "$CMD" in
  start)
    do_start
    ;;
  stop)
    do_stop
    ;;
  restart)
    do_stop
    do_start
    ;;
  status)
    do_status
    ;;
  logs)
    do_logs
    ;;
esac
