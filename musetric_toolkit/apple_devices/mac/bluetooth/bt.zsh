#!/bin/zsh
emulate -L zsh
set -u

here=${0:A:h}
source $here/../../settings.zsh

home=$APPLE_DEVICES_HOME/bluetooth
app="$home/Musetric Agent Bluetooth.app"
wait_seconds=${BT_WAIT:-40}

usage() {
  print -u2 "usage: bt.zsh list | connect <address> | disconnect <address>"
  exit 2
}

case ${1:-} in
  list) (( $# == 1 )) || usage ;;
  connect|disconnect) (( $# == 2 )) || usage ;;
  *) usage ;;
esac

if [[ ! -d $app ]]; then
  print -u2 "no build of the app; run build.zsh"
  exit 1
fi

mkdir -p $home/runs
out=$home/runs/$(date +%Y%m%d-%H%M%S)-$$-$1.jsonl
err=${out%.jsonl}.stderr

open -W -n -g --stderr $err $app --args "$@" --out $out &
opener=$!

finished() { grep -q '"type":"result"' $out 2>/dev/null; }

deadline=$(( SECONDS + wait_seconds ))
while (( SECONDS < deadline )) && ! finished && kill -0 $opener 2>/dev/null; do
  sleep 0.2
done

[[ -s $err ]] && { print -u2 "app stderr:"; cat $err >&2 }
[[ -e $err && ! -s $err ]] && rm -f $err
[[ -f $out ]] && cat $out

if finished; then
  wait $opener 2>/dev/null
  grep '"type":"result"' $out | grep -q '"ok":true'
  exit
fi

if kill -0 $opener 2>/dev/null; then
  kill $opener 2>/dev/null
  if grep -q '"waiting":true' $out 2>/dev/null; then
    print -u2 "macOS shows the Bluetooth prompt; only the person at the Mac answers it, within 10 minutes"
  else
    print -u2 "no result after $wait_seconds s; the app is still running"
  fi
  exit 3
fi

print -u2 "the app ended without a result; the last privacy lines about Bluetooth:"
/usr/bin/log show --last 1m --style compact \
  --predicate 'subsystem == "com.apple.TCC" AND eventMessage CONTAINS[c] "bluetooth"' 2>&1 |
  tail -n 15 >&2
exit 4
