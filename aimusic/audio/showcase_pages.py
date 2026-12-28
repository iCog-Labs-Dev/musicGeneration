"""Concise deterministic manager guide; historical projections are read-only."""
from __future__ import annotations

from html import escape
import re

from aimusic.audio.showcase_model import Showcase, ShowcaseFile
from aimusic.audio.showcase_pages_legacy import render_legacy_index_v1, render_legacy_readme_v2


MAX_README_WORDS = 1500


def _md(value: object) -> str:
    text = re.sub(r'([\\`*_{}\[\]()#+.!|~:/\-=])', r'\\\1', str(value))
    return escape(text, quote=False)


def _brief(value: str) -> str:
    """Bound optional human text; complete values remain in canonical records."""
    words = value.split()
    text = ' '.join(words[:12])[:120]
    if text != value:
        text += '…'
    # Delimiters in untrusted prose must not resemble an inline JSON dump.
    text = text.translate(str.maketrans('{}[]', '()()'))
    return _md(text)


def render_readme(showcase: Showcase) -> bytes:
    """Project v3's five-field summaries, never serialized machine objects."""
    if type(showcase) is not Showcase:
        raise ValueError('strict current showcase record required')
    showcase.__post_init__()
    declared = {ref.path for ref in showcase.references()} | {'showcase.json', 'manifest.json'}
    linked: set[str] = set()

    def link(path: str, label: str) -> str:
        ShowcaseFile(path, '0' * 64, 0)
        if path not in declared:
            raise ValueError('undeclared Markdown destination')
        linked.add(path)
        return f'[{_md(label)}]({path})'

    rows = [
        '# AIMusic MIDI-to-audio capability showcase', '',
        '## Purpose', '',
        'This engineering inventory is not a production-quality claim. It shows implemented paths, '
        'bounded checks and counterexamples, not which music sounds better.', '',
        '## Prerequisites for a new render', '',
        '- Ask the operator to check the installed aimusic wheel and audio-render extra with '
        '`python -m pip check`; check the native version with `fluidsynth --version`.',
        '- Probe the Python binding and native library with '
        '`python -c "import fluidsynth; synth = fluidsynth.Synth(); synth.delete()"`. '
        'This creates and deletes a synthesizer without opening audio output.',
        '- A SoundFont is an instrument sample bank. FluidSynth is the synthesizer that turns MIDI '
        'notes into audio using that bank; neither composes the score. Both affect the recorded sound.',
        '- Supply a fresh 12-EDO RenderPackage, an approved SoundFont and its license. '
        'These are caller-supplied; no asset is downloaded or included. '
        'Use fresh work/ZIP destinations with existing private parents.',
        '- The operator runs `python -m aimusic.audio.showcase generate` with explicit package, '
        'SoundFont, license, approval and destination options; exact arguments are in '
        + link('showcase.json', 'showcase.json') + '.',
        '- Recorded asset: ' + _brief(showcase.asset.name) + '. Full hashes and runtime are in the record.', '',
        '## Verify, extract, listen', '',
        '1. Obtain an independently trusted SHA-256 through a separate channel before extraction. '
        'Run `python -m aimusic.audio.showcase verify --archive ARCHIVE --expected-sha256 TRUSTED_DIGEST`. '
        'Verification needs no renderer or SoundFont; a hash is not an authorship signature.',
        '2. Only after success, extract into a fresh trusted-local directory. Keep the directory intact. '
        'Verification does not lock files against later changes.',
        '3. Open README.md in a local Markdown viewer. Start at low volume; relative WAV links may '
        'need an external audio player. If a link fails, re-verify rather than substitute audio.', '',
        '## Tuning comparison', '',
        '12-EDO and 19-EDO divide an octave into 12 and 19 equal steps. The paired fixtures share '
        'eight-bar I–IV–V–I form repeated twice, rhythm, roles, velocities and scale degrees; '
        'their pitch mappings differ. Compare fluidsynth-12 with multitrack-19, then the 12-EDO '
        'lead stem with reference-19. The latter isolates the shared lead progression.', '',
        'Ordinary MIDI carries 12-EDO; independent channel pitch-wheel controls carry 19-EDO. '
        'Steady monophonic windows measure frequency, not polyphonic accuracy. The flattened control '
        'keeps reference note events but zeros wheels; original 19-EDO targets remain unchanged.', '',
        'Package/import examples are refreshed input-route examples, not the controlled tuning pair. '
        'Compare simple additive synthesis with FluidSynth on the same source; compare groove timing '
        'and light cleanup with groove-off. A click is a timing aid, not part of the rough mix.', '',
        '## Condition summaries', '',
    ]
    sources = {source.id: source for source in showcase.sources}
    renders = {render.id: render for render in showcase.renders}
    for condition in showcase.conditions:
        render = renders[condition.render_id]
        source = sources[render.source_id]
        evidence = {item.name: item for item in render.evidence}
        primary = evidence['controlled_tuning'] if condition.id in (
            'reference-19', 'flattened-12-control') else evidence['events']
        limitation = evidence['aesthetic_groove'] if render.config['transformation'] in (
            'groove', 'light_cleanup') else evidence['polyphonic_f0'] if source.identity.get(
                'edo') == 19 else evidence['production_quality']
        audio = next(output.file for output in render.outputs if output.kind == 'rough_mix')
        rows.extend((
            f'### {_md(condition.id)}', '',
            f'- How rendered: {_md(source.id)} ({_md(source.kind)}); '
            f'{_md(render.backend["renderer"])}; {_md(render.config["transformation"])}; '
            f'{_md(render.tuning_route)}. ' + link(audio.path, 'Audio') + '.',
            f'- Demonstrates: {_md(condition.demonstrates)}',
            f'- Included because: {_md(condition.included_because)}',
            f'- Result: {_md(condition.status)}; {_md(primary.name)} {_md(primary.state)} '
            f'({_brief(primary.reason)}). ' + link(primary.files[0].path, 'Evidence') + '.',
            f'- Principal limitation: {_md(limitation.name)} {_md(limitation.state)} '
            f'({_brief(limitation.reason)}).', '',
        ))
    rows.extend((
        '## Evidence states', '',
        'admitted means required implemented gates passed. rejected_control is a retained counterexample, '
        'not a positive render. passed/failed describe only the named method. event_only is event-only '
        'MIDI evidence, not frequency measurement; unmeasured means no result; excluded means no claim; '
        'not_applicable means the check does not apply.', '',
        f'Optional m2a bridge: {_md(showcase.bridge.status)} — {_brief(showcase.bridge.reason)}. '
        'An unavailable bridge has no demonstrated audio; native output is never substituted. '
        'Installation details and any outputs are linked below.', '',
        'Non-claims: ' + ', '.join(_md(item.replace('_', ' ')) for item in showcase.limitations) + '.', '',
        '## Canonical records and files', '',
        link('showcase.json', 'Complete conditions, provenance and source identities') + '; '
        + link('manifest.json', 'Exact inventory and hashes') + '.', '',
        'Remaining declared files include source intent, stems, click, expressive MIDI, groove differences '
        'and reports. Filenames identify their role; all technical detail stays in these records.', '',
    ))
    for path in sorted(declared - linked):
        rows.append('- ' + link(path, path))
    rows.append('')
    text = '\n'.join(rows)
    if len(text.split()) > MAX_README_WORDS:
        raise ValueError('README exceeds 1500-word presentation budget')
    return text.encode('utf-8')


__all__ = ['render_readme', 'render_legacy_index_v1', 'render_legacy_readme_v2']
