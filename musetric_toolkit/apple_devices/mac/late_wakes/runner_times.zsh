#!/bin/zsh
emulate -L zsh
set -eu

here=${0:A:h}
if (( $# < 1 || $# > 3 )); then
  print -u2 "usage: runner_times.zsh <log of the job> [local run with --report-time] [threads, 3]"
  exit 2
fi
log=${1:A}
local_run=${2:-}
threads=${3:-3}
work=$(mktemp -d)
trap 'rm -r $work' EXIT

sed -n '/Running tests\/studio\/main.rs/,/test result:/p' $log > $work/section
start=$(sed -nE '1s/.*T([0-9:.]+)Z.*/\1/p' $work/section)
sed -nE 's/.*T([0-9:.]+)Z test ([^ ]+) \.\.\. ([A-Za-z]+).*/\1 \3 \2/p' $work/section > $work/done
touch $work/local
if [[ -n $local_run ]]; then
  sed -nE 's/^test ([^ ]+) .* <([0-9.]+)s>.*/\1 \2/p' $local_run > $work/local
fi
awk '{ print $3 }' $work/done | LC_ALL=C sort |
  awk -v known=$work/local '
    BEGIN { while ((getline line < known) > 0) { split(line, part, " "); took[part[1]] = part[2] } }
    { print $1, ($1 in took) ? took[$1] : -1 }' > $work/names
awk -v start=$start -v threads=$threads -f $here/runner_times.awk $work/done $work/names |
  sort -rn | tee $work/times
awk '{ runner += $1; if ($2 >= 0) here += $2 }
  END { printf "tests %d, runner sum %.1f s, local sum %.1f s\n", NR, runner, here }' $work/times
