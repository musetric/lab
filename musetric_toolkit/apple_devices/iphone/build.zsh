#!/bin/zsh
emulate -L zsh
set -u

here=${0:A:h}
source $here/../settings.zsh
source $here/../signs.zsh
need BUNDLE_PREFIX DEVELOPMENT_TEAM

typeset -A projects=(
  keep PhoneKeep
  drive PhoneDrive
  check PhoneCheck
  interrupter Interrupter
)

usage() {
  print -u2 "usage: build.zsh [keep] [drive] [check] [interrupter]"
  exit 2
}

(( $# )) || usage
for name; do
  (( ${+projects[$name]} )) || usage
done

take_sign mac "builds: ${*} for an iPhone, without sound" iphone || exit 1
trap 'drop_sign mac' EXIT

export BUNDLE_PREFIX DEVELOPMENT_TEAM SOURCE OUT RUNNER=$here/runner
failed=0
for name; do
  SOURCE=$here/$name
  OUT=$APPLE_DEVICES_HOME/$name
  mkdir -p $OUT
  scheme=${projects[$name]}UITests
  action=build-for-testing
  if [[ $name == interrupter ]]; then
    scheme=Interrupter
    action=build
    python3 -I $SOURCE/ring.py $OUT/ring.wav && afconvert -f caff -d LEI16 $OUT/ring.wav $OUT/bench-ring.caf || exit 1
  fi
  xcodegen generate --quiet --spec $SOURCE/project.yml --project-root $SOURCE --project $OUT || exit 1
  if nice -n 15 xcodebuild $action -project $OUT/${projects[$name]}.xcodeproj -scheme $scheme \
    -destination ${BUILD_DESTINATION:-generic/platform=iOS} -derivedDataPath $OUT/build \
    -allowProvisioningUpdates -jobs 2 > $OUT/build.log 2>&1; then
    print "$name: built in $OUT/build"
  else
    print -u2 "$name: the build failed, see $OUT/build.log"
    failed=1
  fi
done
exit $failed
