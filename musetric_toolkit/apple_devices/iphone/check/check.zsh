#!/bin/zsh
emulate -L zsh
set -u

here=${0:A:h}
source $here/../../settings.zsh
need IPHONE_UDID

home=$APPLE_DEVICES_HOME/check
runs=($home/build/Build/Products/*.xctestrun(N))
if (( $#runs != 1 )); then
  print -u2 "no single build of check; run build.zsh check"
  exit 1
fi

read_page() {
  local test=$1 page=${2:-}
  if [[ -n $page ]]; then
    xcrun devicectl device process launch --device $IPHONE_UDID --terminate-existing \
      --payload-url $page --quiet com.apple.Preferences > /dev/null 2>&1
    sleep 2
  fi
  xcodebuild test-without-building -xctestrun $runs[1] -destination "platform=iOS,id=$IPHONE_UDID" \
    -only-testing:PhoneCheckUITests/PhoneCheck/$test > $home/$test.log 2>&1
  grep -E '^CHECK|Test Case .*(passed|failed)|Timed out' $home/$test.log
}

read_page testDevice
read_page testSafari 'prefs:root=SAFARI'
read_page testUpdates 'prefs:root=General&path=SOFTWARE_UPDATE_LINK'
read_page testFocus 'prefs:root=DO_NOT_DISTURB'
