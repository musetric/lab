#!/bin/zsh
emulate -L zsh
set -u

here=${0:A:h}
source $here/../../settings.zsh

home=$APPLE_DEVICES_HOME/audio
bin=$home/musetric-agent-audio
if [[ ! -x $bin || $here/main.swift -nt $bin ]]; then
  $here/build.zsh >&2 || { print -u2 "the build failed"; exit 1 }
fi

case ${1:-} in
  set-output|set-input|set-system-output|volume|mute|restore)
    $bin "$@" | tee -a $home/changes.jsonl
    exit ${pipestatus[1]}
    ;;
  *)
    exec $bin "$@"
    ;;
esac
