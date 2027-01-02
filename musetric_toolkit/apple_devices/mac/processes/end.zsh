#!/bin/zsh
emulate -L zsh; set -u; typeset -F SECONDS
me=$(id -u)
told() { print -r -- "end.zsh: $*" >&2; }
signal_of() { local s=${1:-TERM}; s=${s#-}; s=${s#SIG}; print -r -- $s; }
read_pid() {
  local line state w m d t y
  state=$(ps -o stat= -p $1 2>/dev/null) || return 1
  [ -n "$state" ] && [[ $state != Z* ]] || return 1
  line=$(ps -o ppid=,uid=,lstart=,command= -p $1 2>/dev/null) || return 1
  [ -n "$line" ] || return 1
  read -r ppid uid w m d t y cmd <<< "$line"
  start="$w $m $d $t $y"
}
termed=(); typeset -A termed_cmd termed_start
wait_tenths=50
ours=($$)
() { local at=$$ up; while up=$(ps -o ppid= -p $at 2>/dev/null) && up=${up// /} && [ -n "$up" ] && (( up > 1 )); do ours+=($up); at=$up; done }
end_one() {
  local pid=$1 sig=$2
  [[ $pid == <-> ]] && (( pid > 1 )) || { told "left $pid: not a pid to end"; return 1; }
  (( ${ours[(Ie)$pid]} )) && { told "left $pid: end.zsh itself or its caller"; return 1; }
  read_pid $pid || { told "left $pid: gone"; return 1; }
  [ "$uid" = "$me" ] || { told "left $pid: of user $uid: $cmd"; return 1; }
  kill -$sig $pid 2>/dev/null || { told "left $pid: the kill failed: $cmd"; return 1; }
  told "ended $pid (parent $ppid, $sig): $cmd"
  if [ "$sig" = TERM ]; then termed+=($pid); termed_cmd[$pid]=$cmd; termed_start[$pid]=$start; fi
}
settle() {
  local result=$1 pid left
  (( ${#termed} )) || return $result
  local -F began=$SECONDS waited=0
  while :; do
    left=()
    for pid in $termed; do read_pid $pid && left+=($pid); done
    waited=$(( SECONDS - began ))
    (( ${#left} )) && (( waited * 10 < wait_tenths )) || break
    sleep 0.1
  done
  for pid in $left; do
    read_pid $pid || continue
    [ "$uid" = "$me" ] && [ "$cmd" = "${termed_cmd[$pid]}" ] && [ "$start" = "${termed_start[$pid]}" ] ||
      { told "left $pid: still there after TERM, but not the process that got it: $cmd"; continue; }
    kill -KILL $pid 2>/dev/null || { told "left $pid: KILL failed: $cmd"; continue; }
    told "ended $pid (parent $ppid, KILL, still there $(printf %.1f $waited) s after TERM): $cmd"
  done
  return $result
}
kids() {
  local parent=$1 child
  for child in $(pgrep -P $parent 2>/dev/null); do
    read_pid $child && [ "$ppid" = "$parent" ] && print -r -- $child
  done
}
children() {
  local parent=$1 sig=$2 any=1 child
  for child in $(kids $parent); do end_one $child $sig && any=0; done
  return $any
}
below() {
  local top=$1 sig=$2 any=1 child
  for child in $(kids $top); do
    below $child $sig && any=0
    end_one $child $sig && any=0
  done
  return $any
}
tree() {
  local any=1
  below $1 $2 && any=0
  end_one $1 $2 && any=0
  return $any
}
by_pid() {
  local pid=$1 want=$2 sig=$3
  [[ $pid == <-> ]] || { told "left '$pid': not a pid"; return 1; }
  read_pid $pid || { told "left $pid: gone"; return 1; }
  [ "$cmd" = "$want" ] || [ "${cmd#"$want "}" != "$cmd" ] || { told "left $pid: its command is not $want: $cmd"; return 1; }
  end_one $pid $sig
}
case ${1:-} in
children|below|tree)
  [ $# -ge 2 ] && [[ $2 == <-> ]] || { told "usage: end.zsh $1 <pid> [signal]"; exit 2; }
  $1 $2 $(signal_of ${3:-}); settle $? ;;
pid)
  [ $# -ge 3 ] || { told "usage: end.zsh pid <pid> <command> [signal]"; exit 2; }
  by_pid $2 "$3" $(signal_of ${4:-}); settle $? ;;
pidfile)
  [ $# -ge 3 ] || { told "usage: end.zsh pidfile <file> <command> [signal]"; exit 2; }
  [ -f "$2" ] || { told "left: no file $2"; exit 1; }
  pid=$(head -1 "$2" | tr -cd '0-9')
  by_pid "$pid" "$3" $(signal_of ${4:-}); settle $? ;;
list)
  [ $# -ge 2 ] || { told "usage: end.zsh list <file> [signal]"; exit 2; }
  [ -f "$2" ] || { told "left: no file $2"; exit 1; }
  sig=$(signal_of ${3:-}); any=1
  while read -r pid want; do
    [ -n "$pid" ] || continue
    by_pid "$pid" "$want" $sig && any=0
  done < "$2"
  settle $any; exit $any ;;
treelist)
  [ $# -ge 2 ] || { told "usage: end.zsh treelist <file> [signal]"; exit 2; }
  [ -f "$2" ] || { told "left: no file $2"; exit 1; }
  sig=$(signal_of ${3:-}); any=1
  while read -r pid want; do
    [ -n "$pid" ] || continue
    [[ $pid == <-> ]] && read_pid $pid || continue
    [ "$cmd" = "$want" ] || [ "${cmd#"$want "}" != "$cmd" ] || { told "left $pid: its command is not $want: $cmd"; continue; }
    tree $pid $sig && any=0
  done < "$2"
  settle $any; exit $any ;;
*)
  told "usage: end.zsh children|below|tree <pid> [signal] | pid <pid> <command> [signal] | pidfile <file> <command> [signal] | list|treelist <file> [signal]"
  exit 2 ;;
esac
