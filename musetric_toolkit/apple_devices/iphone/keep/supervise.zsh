log() { print -r -- "$(date '+%F %T') supervisor: $*"; }
present() { "$PHONE_PYTHON" -P -m pymobiledevice3 usbmux list 2>/dev/null | grep -q "$IPHONE_UDID"; }
passcode_missed=42
delay=60
while true; do
  if ! present; then
    log "waiting for the iPhone"
    until present; do sleep 15; done
  fi
  log "starting the keeper; the phone asks for the passcode if Automation Mode is off"
  started=$SECONDS
  TEST_RUNNER_KEEP_SECONDS=31536000 xcodebuild test-without-building \
    -xctestrun "$XCTESTRUN" -destination "platform=iOS,id=$IPHONE_UDID" \
    -only-testing:PhoneKeepUITests/KeepAutomation/testKeepAutomation 2>&1 |
    awk -v missed=$passcode_missed '/Timed out while enabling automation mode/ { timed_out = 1 }
      /^KEEP [0-9]+ s/ && $2 % 3600 >= 60 { next }
      { print; fflush() }
      END { exit timed_out ? missed : 0 }'
  codes=(${pipestatus[@]})
  if (( codes[2] == passcode_missed )); then
    log "the passcode was not entered in time; asking again when the phone is plugged in again, or on: launchctl kickstart -k gui/$UID/$LABEL"
    while present; do sleep 15; done
    log "the iPhone is away"
    delay=60
    continue
  fi
  if (( SECONDS - started < 600 )); then
    (( delay = delay * 2 > 3600 ? 3600 : delay * 2 ))
  else
    delay=60
  fi
  log "the keeper ended (xcodebuild exit ${codes[1]}); starting again in $delay s"
  sleep $delay
done
