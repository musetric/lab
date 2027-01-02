#!/bin/zsh
emulate -L zsh
set -eu

here=${0:A:h}
source $here/../../settings.zsh

export CARGO_TARGET_DIR=$APPLE_DEVICES_HOME/late_wakes/target
cargo build --release --locked --manifest-path $here/Cargo.toml
print $CARGO_TARGET_DIR/release/liblatewake.dylib
