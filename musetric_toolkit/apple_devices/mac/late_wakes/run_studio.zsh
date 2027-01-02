#!/bin/zsh
emulate -L zsh
set -eu

here=${0:A:h}
source $here/../../settings.zsh
source $here/../../signs.zsh

if (( $# < 2 )); then
  print -u2 "usage: run_studio.zsh <worktree of musetric> <output file> [test filters]"
  exit 2
fi
worktree=${1:A}
out=${2:A}
shift 2

take_sign cpu "a studio run with late wakes" aloud iphone
trap 'drop_sign cpu' EXIT

library=$($here/build.zsh | tail -1)
cd $worktree/packages/server
bin=$(cargo test -p musetric-native-engine --locked --test studio --no-run --message-format=json |
  sed -nE 's/.*"executable":"([^"]+)".*/\1/p' | tail -1)
if [[ ! -x $bin ]]; then
  print -u2 "no studio binary"
  exit 1
fi

cd $worktree/packages/nativeEngine
export RUSTC_BOOTSTRAP=1
export DYLD_INSERT_LIBRARIES=$library
$bin --test-threads=3 -Z unstable-options --report-time "$@" > $out 2>&1 || true
unset DYLD_INSERT_LIBRARIES

grep -o 'test result.*' $out
grep -E '^test .* FAILED' $out || true
sed -nE 's/^test .* <([0-9.]+)s>.*/\1/p' $out |
  awk '{ sum += $1 } END { printf "sum of the tests %.1f s\n", sum }'
