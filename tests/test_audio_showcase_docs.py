"""Static contract checks for the capability-showcase operator guide."""
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / 'docs/audio-capability-showcase.md'


class TestShowcaseDocumentation(unittest.TestCase):
    def test_demo_source_guide_describes_shared_v3_not_short_historical_fixtures(self):
        text = (ROOT / 'docs/audio-demo-sources.md').read_text(encoding='utf-8')
        prose = ' '.join(text.split())
        for phrase in ('aimusic.listening-sources/3', '(0, 2, 4, 5, 7, 9, 11)',
                       '(0, 3, 6, 8, 11, 14, 17)', 'I–IV–V–I', 'composition_id',
                       'logical_note_id', 'scale_degree', '96/16/48/64', '64 windows',
                       '48 kHz', 'monophonic lead projection', 'original 19-EDO targets',
                       'not a temperament comparison', 'Polyphonic f0 remains **unmeasured**'):
            self.assertIn(phrase, prose)
        for stale in ('(v1)', 'aimusic.listening-sources/1', 'aimusic.listening-sources/2',
                      'Short 19-EDO', 'Two bars / 4 s', '4.5 s file horizon',
                      'fixed targets, no RNG', 'Fixed 19-EDO sources record seed `null`',
                      '[12000,36000)', 'short source/preview'):
            self.assertNotIn(stale, prose)

    def test_documented_controlled_programs_match_generated_midi(self):
        import io
        import mido
        from aimusic.audio.demo_sources import build_source

        text = (ROOT / 'docs/audio-demo-sources.md').read_text(encoding='utf-8')
        expected = {
            'fixture-12': [0, 33, 0, 81],
            'reference-19': [81],
            'multitrack-19': [0, 33, 0, 0, 0, 81],
        }
        for name, programs in expected.items():
            midi = mido.MidiFile(file=io.BytesIO(build_source(name)[0]))
            actual = [message.program for track in midi.tracks for message in track
                      if message.type == 'program_change']
            self.assertEqual(actual, programs, name)
        self.assertEqual(text.count('programs 0/33/0/81'), 2)
        self.assertIn('channel 5, program 81', text)

    def test_links_and_commands_are_present(self):
        text = DOC.read_text(encoding='utf-8')
        for target in re.findall(r'\[[^]]+\]\(([^)]+\.md)\)', text):
            self.assertTrue((DOC.parent / target).is_file(), target)
        self.assertIn('python -m aimusic.audio.showcase generate', text)
        self.assertIn('python -m aimusic.audio.showcase verify', text)
        for option in ('--package', '--soundfont', '--soundfont-license',
                       '--work-root', '--out', '--archive', '--expected-sha256'):
            self.assertIn(option, text)

    def test_layout_trust_playback_and_evidence_are_explicit(self):
        text = DOC.read_text(encoding='utf-8')
        prose = ' '.join(text.split())
        for phrase in ('aimusic.showcase-archive/3', 'aimusic.showcase/2',
                       'manifest.json', 'showcase.json', 'README.md',
                       'channel separate from the ZIP', 'not a signature',
                       'fresh trusted-local directory', 'serving-time lock',
                       'no embedded players', 'low volume', '`event_only`', '`unmeasured`',
                       '`excluded`', '`rejected_control`', 'polyphonic f0'):
            self.assertIn(phrase, prose)

    def test_current_instructions_use_markdown_not_html_players(self):
        text = ' '.join(DOC.read_text(encoding='utf-8').split())
        for phrase in ('Open `README.md`', 'Markdown viewer', 'external audio player',
                        'relative WAV links', 'Only after successful verification',
                        'read-only', 'version-1', 'Current version-3 acceptance status',
                        '723fd5d0e405002824c5842be82aa3afb8b37dae439adb793ca16edea0fd4291',
                        'a92ab62a37ed22fc6bfe7fe2b0bbddd320b930b69ddf54f09b2c04b890d094bb'):
            self.assertIn(phrase, text)
        for stale in ('Open `index.html`', 'native labelled players',
                       'index.html deterministic readable projection',
                       'Current native showcase acceptance status',
                       '99fb8e19a28a83ef77e5376838d99f2e3d3851a3c133f489e9061903bff11f27'):
            self.assertNotIn(stale, text)

    def test_treatment_and_control_comparison_guidance_is_explicit(self):
        text = ' '.join(DOC.read_text(encoding='utf-8').split())
        for phrase in ('## Compare sources and treatments', 'additive synthesis',
                       'groove', 'light cleanup', 'role stems', 'click',
                       'pitch-wheel', 'original 19-EDO targets',
                       '8 bars', '16 positive-velocity note-on events'):
            self.assertIn(phrase, text)

    def test_manager_flow_current_matrix_and_legacy_contracts_are_explained(self):
        text = ' '.join(DOC.read_text(encoding='utf-8').split())
        for phrase in ('1,500 whitespace-delimited words', 'no inline serialized JSON',
                       'SoundFont is an instrument sample bank', 'FluidSynth is the synthesizer',
                       'python -m pip check', 'fluidsynth --version', 'aimusic.showcase-matrix/3',
                       'aimusic.listening-sources/3', 'composition_id', 'scale_degree',
                       'logical_note_id', 'demonstrates', 'included_because',
                       'refreshed input-route examples', 'not the controlled tuning pair',
                       'version-2 Markdown', 'version-1 HTML', 'original projection bytes',
                       'How rendered', 'Demonstrates', 'Included because', 'Result', 'Principal limitation'):
            self.assertIn(phrase, text)

    def test_installed_posix_and_powershell_workflows_are_documented(self):
        text = DOC.read_text(encoding='utf-8')
        for phrase in ('## Installed-wheel workflow', '```sh', '```powershell',
                       'python -m pip install', 'aimusic[audio-render]',
                       'generate-audio-showcase', 'verify-audio-showcase',
                       '$Package', '$SoundFont', '$WorkRoot', '$Archive',
                       'caller-owned', 'existing parents', 'fresh destinations',
                       'outside the checkout', 'POSIX', 'PowerShell'):
            self.assertIn(phrase, text)

    def test_prerequisites_probe_binding_and_native_load_in_each_workflow(self):
        text = DOC.read_text(encoding='utf-8')
        probe = '-c "import fluidsynth; synth = fluidsynth.Synth(); synth.delete()"'
        self.assertIn('Python binding and native library', text)
        self.assertIn('without opening audio output', text)
        for section, command in (('## Generate from explicit trusted inputs', 'python'),
                                 ('### POSIX', 'python'), ('### PowerShell', '& $Python')):
            block = text.split(section, 1)[1].split('\n##', 1)[0]
            with self.subTest(section=section):
                self.assertIn(command + ' -m pip check', block)
                self.assertIn(command + ' ' + probe, block)
                self.assertNotIn('.start(', block)

    def test_every_required_nonclaim_and_private_exclusion_is_named(self):
        text = ' '.join(DOC.read_text(encoding='utf-8').casefold().split())
        for term in ('mts', 'general mpe', 'arbitrary-import tuning',
                     'aesthetic groove', 'role recognizability', 'rhythm scorer',
                     'note scorer', 'clap', 'fad', 'restyle', 'mastering',
                     'paid services', 'production quality', 'soundfont bytes',
                     'credentials', 'private blind maps', 'reviewer identities',
                     'findings'):
            self.assertIn(term, text)


if __name__ == '__main__':
    unittest.main()
