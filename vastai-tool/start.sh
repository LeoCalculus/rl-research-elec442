#!/bin/sh
# Start Vast remote and open it in the browser (Linux twin of start.bat).
exec python3 "$(dirname "$0")/server.py" "$@"
