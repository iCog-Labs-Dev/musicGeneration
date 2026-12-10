# Headless instrument previews

An optional renderer plays exported multitrack MIDI with local virtual
instruments and writes an MP3. It is a listening tool alongside the production
audio pipeline. It reads the MIDI as an artifact after generation.

Install the optional host with `python -m pip install -e '.[audio-vst3]'`.
Install LAME and make it available on PATH. A palette assigns an instrument to
each named MIDI track that contains notes. This example shows two assignments.

```json
{
  "comping": {
    "plugin": "instruments/Kontakt 8.vst3",
    "preset": "presets/Piano Uno.vstpreset",
    "midi_channel": 1
  },
  "drums": {"timidity": true}
}
```

Resolve paths relative to the palette and use plug-in builds for the render
machine. Create the Kontakt preset once with its sample library loaded. The
`midi_channel` field uses channels 1–16 and can route a track to a single-channel
preset. Other assignments may include numeric `gain_db` and documented host
parameter names under `parameters`. Tracks assigned to TiMidity require it on
PATH.

```sh
python -m aimusic.audio.vst3_preview score.mid palette.json preview.mp3
```

Add `--reference earlier.mp3` to match RMS over the music. The renderer applies
a peak ceiling, which may leave the new preview slightly quieter.

On macOS, compile Apple's sampler helper for EXS24 instruments.

```sh
swiftc scripts/apple_sampler_preview.swift -o /tmp/aimusic-apple-sampler
```

A sampler assignment names `apple_instrument` and `apple_sampler`. The SoCal
preview uses the installed kit's `socal_instrument` EXS file and the folder of
consolidated CAF files in `socal_samples`. It plays the kit's stored velocity
layers, uses separate closed and open hi-hat groups, and maps general MIDI
tom notes 45 and 50 to the closest SoCal toms. This path reproduces the kit
samples and their note mapping. GarageBand's channel-strip processing stays
in GarageBand.

This workflow was exercised with 12-EDO. A plug-in track with nonzero pitch
bends requires `channel_bends_verified`. Check simultaneous bends on the
target instrument before using this flag, and leave `midi_channel` unset to
retain separate channels.

To preview the bass one octave higher, copy the exported MIDI with:

```sh
python scripts/transpose_preview_bass.py score.mid bass-up.mid --octaves 1
```
