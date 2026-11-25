#!/bin/zsh
# Start a thermal tunnel inspection run.
#
# THIS WINDOW IS NOT AN E-STOP. "Start Spot.command" doubles as the class E-stop
# because the SCOPE console commands motion. This application does not: it takes
# no lease, owns no E-stop and never sends the robot anywhere. You drive with the
# tablet, and the tablet keeps the E-stop. Closing this window stops the
# recording and nothing else.
#
# Quitting (q or Ctrl-C) finishes the recording and writes the report.
set -u
setopt no_bg_nice

cd -- "$(dirname -- "$0")"
host="${SPOT_HOST:-192.168.80.3}"
user_name="${SPOT_USER:-user}"
service="SCOPE Spot"          # the same Keychain entry the console uses
runs="${THERMAL_RUNS:-runs}"
python=".venv/bin/python"

pause() { read -r '?Press Return to close…'; }
fail() { echo; echo "$@"; pause; exit 1; }

# 1. This laptop: environment, SDK, and no second copy already running.
if [[ ! -x "$python" ]]; then
    fail "No Python environment yet. In this folder run:" \
         "  python3 -m venv .venv && .venv/bin/python -m pip install -r requirements-console.txt"
fi
if [[ ! -d "spot-sdk/python" ]]; then
    fail "The Spot SDK checkout is missing. Put it at ./spot-sdk (see README)."
fi
if ! "$python" -c 'import bosdyn.client, numpy, scipy, PIL, rerun' 2>/dev/null; then
    fail "The Python environment is missing packages this needs. Run:" \
         "  .venv/bin/python -m pip install -r requirements-console.txt"
fi
if pgrep -f 'python -m thermal live' >/dev/null 2>&1; then
    fail "A thermal run is already going in another window. Quit that one first."
fi

# 2. The robot: reachable on this network before anything starts.
echo "Looking for Spot at $host…"
if ! nc -z -G 3 "$host" 443 >/dev/null 2>&1; then
    fail "Spot at $host is not reachable." \
         "  Join Spot's Wi-Fi (the network name is printed on the robot), then run this again." \
         "  If the robot has another address, run: SPOT_HOST=<address> zsh \"Start Thermal Inspection.command\""
fi

# 3. The password: the same Keychain entry the console saves, asked for once.
if ! security find-generic-password -s "$service" -a "$user_name" >/dev/null 2>&1; then
    echo "Save the Spot password for '$user_name' once. It goes in your macOS Keychain, not in any file."
    security add-generic-password -s "$service" -a "$user_name" -w || { pause; exit 1; }
fi
password="$(security find-generic-password -s "$service" -a "$user_name" -w)" || { pause; exit 1; }

# 4. The run. Everything stays on this machine; nothing is fetched or uploaded.
echo
echo "Thermal inspection, reading only. No lease, no E-stop, no movement commands."
echo "  Power on and stand the robot from the tablet, point the thermal camera, then walk it."
echo "  Ctrl-C here finishes the recording and writes the report."
echo "  The run stops itself if the payload or the robot gets too hot."
echo
if [[ -n "${THERMAL_ROUTE:-}" ]]; then
    echo "Measuring against the saved route $THERMAL_ROUTE."
    route_args=(--route "$THERMAL_ROUTE")
else
    echo "No saved route given, so this run saves its own for next time."
    echo "  To compare with a previous visit: THERMAL_ROUTE=runs/<run>/route.json THERMAL_PREVIOUS=runs/<run>"
    route_args=()
fi
previous_args=()
if [[ -n "${THERMAL_PREVIOUS:-}" ]]; then
    previous_args=(--previous "$THERMAL_PREVIOUS")
    echo "Comparing against $THERMAL_PREVIOUS."
fi
echo

SPOT_PASSWORD="$password" "$python" -m thermal live \
    --host "$host" --user "$user_name" \
    "${route_args[@]}" "${previous_args[@]}" ${THERMAL_ARGS:-}
status=$?
unset password

if (( status != 0 )); then
    echo
    echo "The run ended with exit $status."
    echo "  InvalidLoginError: wrong saved password. Fix it with:"
    echo "    security delete-generic-password -s \"$service\" -a \"$user_name\""
    echo "  Robot unreachable: join Spot's Wi-Fi and check the address ($host)."
    echo "  Nothing was ever sent to the robot, so it is where you left it."
fi
pause
