#!/bin/zsh
emulate -L zsh
set -euo pipefail

here=${0:A:h}
source $here/../../settings.zsh

flags=()
out=$APPLE_DEVICES_HOME/audio/musetric-agent-audio
if (( $# == 2 )) && [[ $1 == --no-writes ]]; then
  flags=(-D MUSETRIC_NO_WRITES)
  out=${2:A}
elif (( $# != 0 )); then
  print -u2 "usage: build.zsh [--no-writes <file>]"
  exit 2
fi

mkdir -p ${out:h}
swiftc -O -target arm64-apple-macos13 -framework CoreAudio $flags -o $out.new $here/main.swift
mv -f $out.new $out
