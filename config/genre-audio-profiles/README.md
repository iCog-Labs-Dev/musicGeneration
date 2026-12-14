# Sam SSD instrument profiles

`fusion-profile.yaml` and `prog-profile.yaml` select the local headless
stereo palettes for jazz fusion and progressive rock. Point the workspace
`music-generation-priors.json` entries under `rough_mix_profiles` to these
YAML files to use them for generation.

Both palettes use Analog Lab on Sam SSD, SoCal drums from the Apple sound
library, and the captured presets in the sibling workspace's
`outputs/analog-lab-listening` directory. The comping uses A Rhodes For You
with its original pad muted and Cinema Strings Pad layered underneath.
Progressive rock also uses TiMidity for guitar.

The presets, installed plug-in, sample library, and trained prior bundles
live outside this repository. Unavailable instruments use the portable
renderer for their tracks.
