# apple_devices

Tools with which a check or a measurement drives a Mac and an iPhone attached
to it over USB: the phone's buttons, taps and pages, the Mac's sound devices
and headphones, and the late wakes of a CI runner. The stands that use them
live elsewhere.

| Tool | What it does |
| --- | --- |
| [iphone](iphone/readme.md) | keeps the phone ready for UI automation, serves its pages over Web Inspector, presses, taps and drags, interrupts the app with a tone or a call, reads the settings a run depends on |
| [mac/audio](mac/audio) | `audio.zsh`: lists the sound devices, sets the default ones, the volume and the mute, saves them before a test and restores them after; its usage is printed by `audio.zsh help` |
| [mac/bluetooth](mac/bluetooth) | `bt.zsh list`, `connect <address>`, `disconnect <address>`: the paired headphones |
| [mac/processes](mac/processes) | `end.zsh` ends processes only by pid, after reading the command of each; [mine.mjs](mac/processes/mine.mjs) records in the file `MINE_PIDS` what a stand starts, for `end.zsh list` |
| [mac/late_wakes](mac/late_wakes) | a library that makes every timed wake of a program late, as on GitHub's Mac runner, with the scripts that run Musetric's studio tests under it and read the time of each test from a runner's log |

## Settings

Nothing about a machine or a phone is in the repository. `APPLE_DEVICES_HOME`
names a folder outside it, such as `tmp/apple-devices` of the workspace root,
where the builds, logs and screenshots go and where `settings.env` holds one
`NAME=value` a line, without quotes. The environment wins over the file.

| Name | What | Needed by |
| --- | --- | --- |
| `IPHONE_UDID` | the phone | every command for the phone |
| `PHONE_PYTHON` | a Python 3.13 or newer with `pymobiledevice3` | `phone.zsh`, `drive.zsh`, `install.zsh` |
| `BUNDLE_PREFIX` | the prefix of the bundle ids of the runners and the interrupter, such as `com.example.bench` | builds, `phone.zsh`, `drive.zsh` |
| `DEVELOPMENT_TEAM` | the team that signs them | iPhone builds |
| `SIGNING_IDENTITY` | the identity of `codesign` | the Bluetooth build |
| `DEVICE_SIGNS` | the folder of the [signs of devices in use](https://github.com/musetric/headquarters/blob/main/practices/resources.md#share-with-others) | iPhone builds, `drive.zsh start`, `run_studio.zsh` |

Xcode with its command line tools builds everything; the iPhone projects need
`xcodegen` as well, and the late wakes need Rust.

## Rules for a change

- The guards stay: `audio.zsh` sets no volume above 75 without `--force` and
  never touches an aggregate device or a sample rate; `bt.zsh` never pairs or
  forgets a device.
- macOS gives Bluetooth to the app's identifier and signature, and only a
  person answers its prompt: a build with another identity asks again.
- `DYLD_INSERT_LIBRARIES` is exported in the script that starts the test
  binary itself: macOS drops it from protected programs such as `env` and
  `zsh`, and from everything they start.
- `build.zsh --no-writes <file>` of the audio tool makes a copy that reads
  everything and changes nothing: a change is tried with it first.
