#!/bin/zsh
emulate -L zsh
set -u

here=${0:A:h}
source $here/../../settings.zsh
need IPHONE_UDID BUNDLE_PREFIX PHONE_PYTHON DEVICE_SIGNS
export PYTHONPATH=${here:A}/../../../.. PYTHONDONTWRITEBYTECODE=1
exec $PHONE_PYTHON -P -m musetric_toolkit.apple_devices.iphone.drive.drive "$@"
