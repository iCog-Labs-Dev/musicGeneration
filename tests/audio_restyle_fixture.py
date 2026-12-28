"""Create the documented synthetic M3 workspace; never invokes live mode."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from unittest.mock import patch

from tests.test_audio_restyle_orchestration import fixture


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path)
    args = parser.parse_args()
    root = args.workspace.resolve()
    root.mkdir(parents=True, exist_ok=False)
    context, config = fixture(root)
    # One 8-second chunk per role also fits the replay wire-contract minimum.
    config['restyle']['chunk']['max_duration_sec'] = 190.0
    import yaml
    profile = root / 'fixture.yaml'
    profile.write_text(yaml.safe_dump(config))
    (root / 'package.txt').write_text(str(context.package.root) + '\n')
    from aimusic.audio.entry import render_audio
    from aimusic.audio.restyle_cassette import shared_vcr, validate_cassette
    cassette = root / 'synthetic.yaml'
    with patch.dict(os.environ, {'STABILITY_API_KEY': '', 'AIMUSIC_AUDIO_BACKEND': 'native'}), \
         patch('socket.socket.connect', side_effect=AssertionError('network forbidden')):
        with shared_vcr(record_mode='once').use_cassette(str(cassette)):
            render_audio(context.package.root, profile=profile, validate_only=False,
                         restyle_mode='mock', output_dir=root / 'recorded-mock')
    validate_cassette(cassette)
    print(root)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
