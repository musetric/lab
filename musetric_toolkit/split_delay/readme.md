# Stereo delay

Use this on an isolated stereo track when the side channel appears to be
a delayed copy of the center. From the Lab root run

```bash
uv run --locked musetric-split-delay input.flac output_directory
```

The input must be stereo at 44,100 Hz. The tool compares the mid and side
signals over full 15-second windows with an active mid signal. It checks
lags within 100 ms. Each active window must reach an absolute normalized
correlation of 0.95 at the same nonzero lag. The last partial window does
not contribute to the decision. Exit code 2 reports a rejected track or
a file error.

The tool writes the center to both channels of `dry_lead.flac` and the
side signal with opposite polarities to `fx.flac` in a new directory.
Both outputs are 24-bit FLAC. Their sum reconstructs the input to within
rounding for signals in range. The JSON result gives the delay in samples,
the number of active windows, correlation and relative level. Listen to
the result before assigning a role. The center may still contain effects.
Keep these working files separate from any dataset export.
