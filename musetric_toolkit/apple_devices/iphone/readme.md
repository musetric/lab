# iphone

An iPhone driven over USB from a Mac, without anybody at the phone after the
passcode was entered once. The [settings](../readme.md#settings) come first.

```sh
./build.zsh keep drive check interrupter
./install.zsh
```

`install.zsh` loads two launchd agents, which start at login, wait for the
phone while it is away and start again when they end. macOS keeps a launchd
job's shell out of `~/Documents`, so each script goes whole into its agent:
install again after a change.

| Part | What it does |
| --- | --- |
| [inspector](inspector/serve.zsh) | the agent `com.musetric.phone-inspector`: Web Inspector of the phone's pages over CDP on `127.0.0.1:9333`, their list at `/json` |
| [keep](keep) | the agent `com.musetric.phone-keep`: a UI test that runs for a year, so that iOS keeps its Automation Mode on and later runs need no passcode. Between its lines it serves `keep/phone.zsh`: volume, Home, Siri, Control Center, the media card, taps and switches |
| [drive](drive) | `drive/drive.zsh start` runs a second test beside the keeper for the gestures the keeper lacks: a held press, a drag with holds, a pinch, a turn, a wait for a label |
| [interrupter](interrupter) | an app that interrupts Musetric: `xcrun devicectl device process launch --device <udid> <BUNDLE_PREFIX>.Interrupter play SECONDS` plays a tone, `call AFTER RING` brings an incoming call |
| [check](check) | `check/check.zsh` reads the settings a run depends on: brightness, power, Safari's permissions, updates, Focus |

`phone.zsh` and `drive.zsh` without arguments print their commands. Each
prints one JSON answer and exits with 0 when it is done, 1 when it is refused
or failed and 2 without an answer.

## Rules of use

- Only a person enters the passcode. The agent asks for it after a restart of
  the phone or the Mac and after the cable was pulled, and the prompt stands
  for about a minute. A missed prompt comes back when the phone is plugged in
  again or after
  `launchctl kickstart -k gui/$(id -u)/com.musetric.phone-keep`: say so to the
  person at the phone first.
- A second test of the keeper's own app ends the keeper, so every other run
  is an app of its own, as `drive` is.
- In Settings only the microphone switch of Musetric Dev is changed, and
  Auto-Lock only when the phone's owner asked for it; what it was is put back.
- Before a sound, `phone.zsh ping` shows the route and the volume: play only
  to `Speaker`, and return to the same step after. The keeper raises the
  volume to 8 of 16 steps by day and to 4 from 22:00 to 8:00 of the phone's
  time.
- A screenshot, a log and the output of `check` may show what the phone's
  owner keeps there: they stay on the machine and are deleted after reading.

## Rules for a change

- The runners touch only Musetric Dev, Settings and the interrupter, type no
  text, and refuse a screen or a label of passwords, payments, deletion and
  the like. A new command keeps these refusals.
- XCTest halts a test whose app launch fails, so `launch` and `activate` go
  through `devicectl`, never through a runner.
