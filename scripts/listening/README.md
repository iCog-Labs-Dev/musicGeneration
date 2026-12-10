# Listening evaluation

The listening suite runs the same seeded arrangement with the learned prior off
and on. It uses separate jazz fusion and progressive rock chord catalogs.
Each take includes a MIDI file, an MP3, and a row in the run manifest.

Run from the repository root after installing the project. The baseline preview
uses TiMidity, LAME, and macOS `afinfo` on PATH.

- `--matrix full` covers 56 pairs. Each genre has 14 charts at each tuning,
  with at least two minutes of music per take.
- `--matrix balanced` covers 28 pairs. Each genre has one pair per chart,
  split equally between 12-EDO and 19-EDO, with at least three minutes per take.
- Both matrices cover 3/4, 4/4, 5/4, 6/4, 7/4, and 7/8, plus mixed meter.
  Use a separate output directory for a filtered rehearsal.

The learned-prior run uses a denominator-aware corpus bundle. Build it from
your MIDI corpus with the project's optional ML dependencies.

```sh
python -m aimusic.ml.cli train --midi-dir path/to/corpus --output path/to/bundle \
  --edo 12 --alpha 1 --model-version evaluation-all-meters-v1 \
  --meter 3/4 --meter 4/4 --meter 5/4 --meter 6/4 --meter 7/4 --meter 7/8 \
  --groove-family straight --groove-family syncopated
python -m scripts.listening.evaluation_suite --matrix balanced --out outputs/listening
python -m scripts.listening.evaluation_suite --matrix balanced --out outputs/listening \
  --prior-on --prior-bundle path/to/bundle
```

The 19-EDO comparison projects pitch classes into the trained 12-EDO model
for scoring. Its MIDI retains 19-EDO pitch bends. The same chart, tempo,
meter, seed, and arrangement apply in each pair.

From the output directory, run `python /path/to/repo/scripts/listening/check_pairs.py --one-per-chart`
for the balanced matrix or omit `--one-per-chart` for the full matrix.
This writes a paired results file and verifies conductor events, duration,
media existence, and MIDI differences.

Optional `--vst3-dir path/to/palettes` adds instrument previews beside the
TiMidity previews. Put `jazz-fusion.json` and `progressive-rock.json` in that
directory. See [headless previews](../../docs/headless-instrument-previews.md)
for the palette format.

To create the optional Excel review workbook with the Artifact Tool Node
package available to the builder, run the following from the output directory.

```sh
node /path/to/repo/scripts/listening/build.mjs --paired --shortlist
python /path/to/repo/scripts/listening/add_media_links.py --paired
```

Use both flags for the balanced matrix. Omit `--shortlist` for the full
matrix. Keep the workbook next to the MIDI and audio folders so the links work.
