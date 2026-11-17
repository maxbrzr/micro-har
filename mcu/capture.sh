#!/bin/sh
# Read the board's console into a file for N seconds: mcu/capture.sh OUT_FILE SECONDS
# (stty is applied on the open port: macOS resets the baud rate when a port is reopened)
PORT=${PORT:-/dev/cu.usbmodem0010500640213}
if lsof "$PORT" >/dev/null 2>&1; then echo "another process is reading $PORT" >&2; lsof "$PORT" >&2; exit 1; fi
(stty 115200 raw -echo -hupcl; exec cat) < "$PORT" > "$1" &
pid=$!
sleep "$2"
kill "$pid"
