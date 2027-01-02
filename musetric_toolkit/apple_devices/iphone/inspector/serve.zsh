log() { print -r -- "$(date '+%F %T') serve: $*"; }
present() { "$PHONE_PYTHON" -P -m pymobiledevice3 usbmux list 2>/dev/null | grep -q "$IPHONE_UDID"; }
if ! present; then
  log "waiting for the iPhone"
  until present; do sleep 15; done
fi
log "starting on 127.0.0.1:$PORT"
PYTHONUNBUFFERED=1 "$PHONE_PYTHON" -P -m pymobiledevice3 webinspector cdp --udid "$IPHONE_UDID" --port "$PORT" 2>&1 |
  grep --line-buffered -Ev ' INFO |^INFO:'
log "ended (exit ${pipestatus[1]})"
