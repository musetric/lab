#!/bin/zsh
emulate -L zsh
set -euo pipefail

here=${0:A:h}
source $here/../../settings.zsh
need SIGNING_IDENTITY

app="$APPLE_DEVICES_HOME/bluetooth/Musetric Agent Bluetooth.app"
new="$app.new"
rm -rf "$new"
mkdir -p "$new/Contents/MacOS"
swiftc -O -target arm64-apple-macos13 \
  -framework AppKit -framework CoreBluetooth -framework IOBluetooth \
  -o "$new/Contents/MacOS/musetric-agent-bluetooth" $here/main.swift
cp $here/Info.plist "$new/Contents/Info.plist"
plutil -lint "$new/Contents/Info.plist"
codesign --force --sign "$SIGNING_IDENTITY" --identifier com.musetric.agent.bluetooth \
  --timestamp=none "$new"
codesign --verify --deep --strict "$new"
rm -rf "$app"
mv "$new" "$app"
