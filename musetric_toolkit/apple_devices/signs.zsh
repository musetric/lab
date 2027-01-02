need DEVICE_SIGNS

sign_in_the_way() {
  local device
  for device; do
    [[ -e $DEVICE_SIGNS/$device ]] || continue
    grep -q "between sessions" $DEVICE_SIGNS/$device/owner.txt 2>/dev/null || return 0
  done
  return 1
}

take_sign() {
  local device=$1 purpose=$2 tries=0
  shift 2
  mkdir -p $DEVICE_SIGNS
  while sign_in_the_way "$@" || ! mkdir $DEVICE_SIGNS/$device 2>/dev/null; do
    if (( ++tries > 360 )); then
      print -u2 "the sign $device stayed taken for an hour"
      return 1
    fi
    sleep 10
  done
  print -r -- "$purpose; since $(date -u +%FT%TZ) [$$]" > $DEVICE_SIGNS/$device/owner.txt
}

drop_sign() {
  grep -qF "[$$]" $DEVICE_SIGNS/$1/owner.txt 2>/dev/null || return 0
  rm $DEVICE_SIGNS/$1/owner.txt && rmdir $DEVICE_SIGNS/$1
}
