"""Deterministic offline Markdown and read-only v1 HTML projections."""
from __future__ import annotations

from html import escape
import re

from aimusic.audio.showcase_model_v1 import RenderRecord, Showcase, ShowcaseFile, canonical_bytes


def _e(value: object) -> str:
    return escape(str(value), quote=True)


def _json(value: object) -> str:
    return escape(canonical_bytes(value).decode('ascii'), quote=True)


def _link(path: str, label: str) -> str:
    return (f'<a href="{_e(path)}" aria-label="{_e(label)}" download>'
            f'{_e(label)}</a>')


def render_legacy_index_v1(showcase: Showcase) -> bytes:
    """Original byte contract, retained only for version-1 archive verification."""
    if type(showcase) is not Showcase:
        raise ValueError('strict showcase record required')
    showcase.__post_init__()
    sources = {source.id: source for source in showcase.sources}
    renders = {render.id: render for render in showcase.renders}
    rows = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>AIMusic MIDI-to-audio capability showcase</title>',
        '<style>body{font-family:system-ui,sans-serif;max-width:76rem;margin:auto;padding:1rem}'
        'table{border-collapse:collapse;width:100%}th,td{border:1px solid #777;padding:.4rem;vertical-align:top}'
        'code,pre{white-space:pre-wrap;overflow-wrap:anywhere}.status{font-weight:700}'
        'audio{width:min(100%,32rem)}</style></head><body><main>',
        '<h1>AIMusic MIDI-to-audio capability showcase</h1>',
        '<p>This is a transparent engineering inventory, not a production-quality claim.</p>',
        '<section aria-labelledby="identity"><h2 id="identity">Archive identity</h2><dl>',
        f'<dt>Schema</dt><dd><code>{_e(showcase.schema)}</code></dd>',
        f'<dt>Matrix revision</dt><dd><code>{_e(showcase.matrix_revision)}</code></dd>',
        f'<dt>Code revision</dt><dd><code>{_e(showcase.code_revision)}</code></dd>',
        f'<dt>Asset</dt><dd>{_e(showcase.asset.name)}</dd>',
        f'<dt>Approval reference</dt><dd>{_e(showcase.asset.approval_reference)}</dd>',
        f'<dt>SoundFont SHA-256</dt><dd><code>{_e(showcase.asset.soundfont_sha256)}</code></dd>',
        f'<dt>SoundFont bytes</dt><dd>{showcase.asset.soundfont_size}</dd>',
        f'<dt>License SHA-256</dt><dd><code>{_e(showcase.asset.license_sha256)}</code></dd>',
        '</dl>' + _link('showcase.json', 'Download canonical showcase record') + '</section>',
        '<section aria-labelledby="coverage"><h2 id="coverage">Capability coverage</h2>',
        '<table><caption>Fixed showcase conditions and declared status</caption><thead><tr>',
        '<th scope="col">Condition</th><th scope="col">Status</th>',
        '<th scope="col">Source</th><th scope="col">Renderer</th>',
        '<th scope="col">Transformation</th><th scope="col">Tuning route</th>',
        '</tr></thead><tbody>',
    ]
    for condition in showcase.conditions:
        render = renders[condition.render_id]
        source = sources[render.source_id]
        rows.extend((
            '<tr>',
            f'<th scope="row"><a href="#render-{_e(render.id)}" '
            f'aria-label="View render {_e(render.id)}">{_e(condition.id)}</a></th>',
            f'<td class="status">{_e(condition.status)}</td>',
            f'<td>{_e(source.id)} ({_e(source.kind)})</td>',
            f'<td>{_e(render.backend["renderer"])}</td>',
            f'<td>{_e(render.config["transformation"])}</td>',
            f'<td>{_e(render.tuning_route)}</td>',
            '</tr>',
        ))
    rows.append('</tbody></table></section>')
    rows.append('<section aria-labelledby="renders"><h2 id="renders">Renders and evidence</h2>')
    for render in showcase.renders:
        command = ' '.join((render.invocation.module, *render.invocation.arguments))
        rows.extend((
            f'<article id="render-{_e(render.id)}"><h3>{_e(render.id)}</h3><dl>',
            f'<dt>Classification</dt><dd>{_e(render.classification)}</dd>',
            f'<dt>Source</dt><dd>{_e(render.source_id)}</dd>',
            f'<dt>Logical command</dt><dd><code>{_e(command)}</code></dd>',
            f'<dt>Path variable bindings</dt><dd><code>{_json(render.invocation.variables)}</code></dd>',
            f'<dt>Effective configuration</dt><dd><code>{_json(render.config)}</code></dd>',
            f'<dt>Runtime identity</dt><dd><code>{_json(render.runtime)}</code></dd>',
            f'<dt>Backend identity</dt><dd><code>{_json(render.backend)}</code></dd>',
            f'<dt>Tuning route</dt><dd>{_e(render.tuning_route)}</dd></dl>',
            '<h4>Outputs</h4><ul>',
        ))
        for output in render.outputs:
            label = f'Download {render.id} {output.kind}'
            rows.append('<li>')
            if output.file.path.endswith('.wav'):
                rows.append(f'<audio controls preload="metadata" src="{_e(output.file.path)}" '
                            f'aria-label="Play { _e(render.id)} { _e(output.kind)}">'
                            f'{_link(output.file.path, label)}</audio> ')
            rows.append(f'{_link(output.file.path, label)} — {_e(output.kind)}; '
                        f'<code>{_e(output.file.sha256)}</code>; {output.file.size} bytes</li>')
        rows.append('</ul><h4>Evidence</h4><table><thead><tr><th scope="col">Name</th>'
                    '<th scope="col">State</th><th scope="col">Reason and method</th>'
                    '<th scope="col">Files</th></tr></thead><tbody>')
        for evidence in render.evidence:
            evidence_links = ' '.join(_link(item.path, f'Download {evidence.name} evidence')
                                      + f' <code>{_e(item.sha256)}</code>'
                                      for item in evidence.files) or 'None'
            rows.append(f'<tr><th scope="row">{_e(evidence.name)}</th>'
                        f'<td>{_e(evidence.state)}</td><td>{_e(evidence.reason)}; '
                        f'{_e(evidence.method or "no method")}; '
                        f'<code>{_json(evidence.observations)}</code></td>'
                        f'<td>{evidence_links}</td></tr>')
        rows.append('</tbody></table></article>')
    rows.append('</section>')
    rows.append('<section aria-labelledby="sources"><h2 id="sources">Source snapshots</h2><ul>')
    for source in showcase.sources:
        links = ' '.join(_link(item.path, f'Download source {source.id}')
                         + f' <code>{_e(item.sha256)}</code>' for item in source.files)
        rows.append(f'<li><strong>{_e(source.id)}</strong> ({_e(source.kind)}): {links}; '
                    f'identity <code>{_json(source.identity)}</code></li>')
    rows.append('</ul></section>')
    rows.extend((
        '<section aria-labelledby="bridge"><h2 id="bridge">Optional m2a bridge</h2><dl>',
        f'<dt>Status</dt><dd>{_e(showcase.bridge.status)}</dd>',
        f'<dt>Reason</dt><dd>{_e(showcase.bridge.reason)}</dd>',
        f'<dt>Expected pin</dt><dd><code>{_e(showcase.bridge.expected_pin)}</code></dd>',
        f'<dt>Install hint</dt><dd><code>{_e(showcase.bridge.install_hint)}</code></dd>',
        '</dl><ul>',
    ))
    for bridge_output in showcase.bridge.outputs:
        rows.append(f'<li>{_link(bridge_output.path, "Download bridge output")} '
                    f'<code>{_e(bridge_output.sha256)}</code></li>')
    rows.append('</ul></section>')
    rows.append('<section aria-labelledby="limitations"><h2 id="limitations">Explicit limitations '
                'and non-claims</h2><ul>')
    rows.extend(f'<li>{_e(limitation)}</li>' for limitation in showcase.limitations)
    rows.append('</ul></section></main></body></html>')
    return ''.join(rows).encode('utf-8')


def _md(value: object) -> str:
    # Escape text, not destinations. Colons also disable viewer URL autolinking;
    # entity escaping preserves literal HTML-looking text and entity spellings.
    text = re.sub(r'([\\`*_{}\[\]()#+.!|~:/\-=])', r'\\\1', str(value))
    return escape(text, quote=False)


def _md_json(value: object) -> str:
    return _md(canonical_bytes(value).decode('ascii'))


def render_legacy_readme_v2(showcase: Showcase) -> bytes:
    """Project every record into literal Markdown; never accept free-form links."""
    if type(showcase) is not Showcase:
        raise ValueError('strict showcase record required')
    showcase.__post_init__()
    declared = {ref.path for ref in showcase.references()} | {'showcase.json', 'manifest.json'}

    def link(path: str, label: str) -> str:
        ShowcaseFile(path, '0' * 64, 0)  # Normalized, portable ASCII member only.
        if path not in declared:
            raise ValueError('undeclared Markdown destination')
        return f'[{_md(label)}]({path})'

    def reference(ref: ShowcaseFile, label: str) -> str:
        return f'{link(ref.path, label)}; SHA-256: {ref.sha256}; {ref.size} bytes'

    rows = [
        '# AIMusic MIDI-to-audio capability showcase', '',
        'This is a transparent engineering inventory, not a production-quality claim.', '',
        '## Before listening', '',
        'Verify the ZIP using an independently trusted SHA-256 before extraction. '
        'Extract only into a fresh trusted-local directory after verification succeeds.', '',
        'Start at low volume. Open or download the labelled relative WAV links below. '
        'Playback depends on your Markdown viewer and may require an external audio player. '
        'Keep the extracted directory intact; if a link fails, re-verify rather than substitute a file.', '',
        '## Production and treatments', '',
        'A fixture is a deterministic test score, not a newly composed song. A RenderPackage '
        'carries the symbolic composer score and planner metadata; an imported MIDI view '
        'uses note events and inferred roles rather than planner reconciliation.', '',
        'The simple renderer is an additive-synthesis baseline. FluidSynth uses the recorded '
        'SoundFont for instruments. Compare matching sources to separate renderer changes '
        'from changes in the notes. A rough mix combines role stems; a click is a timing aid, '
        'not a musical stem in that mix.', '',
        'Groove changes note timing; light cleanup applies the recorded cleanup treatment '
        'after expression. Compare the expressive MIDI and groove diff with the untreated '
        'condition. Timing changes alone do not establish aesthetic improvement.', '',
        'The direct_12 route uses ordinary equal-tempered MIDI pitches. The channel_pitch '
        'route uses independent channel pitch-wheel controls for tuning. MIDI event-only '
        'checks are not audio-frequency measurements; steady monophonic windows support '
        'bounded frequency checks, not polyphonic pitch certification.', '',
        '## Archive and approved asset', '',
        f'- Record schema: {_md(showcase.schema)}',
        f'- Matrix revision: {_md(showcase.matrix_revision)}',
        f'- Code revision: {_md(showcase.code_revision)}',
        f'- Asset: {_md(showcase.asset.name)}',
        f'- Approval reference: {_md(showcase.asset.approval_reference)}',
        f'- SoundFont SHA-256: {showcase.asset.soundfont_sha256}',
        f'- SoundFont bytes: {showcase.asset.soundfont_size}',
        f'- License SHA-256: {showcase.asset.license_sha256}', '',
        '## Conditions and evidence', '',
    ]
    sources = {source.id: source for source in showcase.sources}
    renders = {render.id: render for render in showcase.renders}
    entries: list[tuple[str, str, RenderRecord]] = []
    conditioned: set[str] = set()
    for condition in showcase.conditions:
        render = renders[condition.render_id]
        conditioned.add(render.id)
        entries.append((condition.id, condition.status, render))
    for render in showcase.renders:
        if render.id not in conditioned:
            entries.append((f'Render {render.id} (additional canonical record)',
                            'not listed in the fixed condition matrix', render))
    for heading, status, render in entries:
        source = sources[render.source_id]
        rows.extend((
            f'### {_md(heading)}', '',
            f'- Status: {_md(status)}',
            f'- Render: {_md(render.id)}; classification: {_md(render.classification)}',
            f'- Source: {_md(source.id)}; kind: {_md(source.kind)}',
            f'- Renderer: {_md(render.backend["renderer"])}',
            f'- Transformation: {_md(render.config["transformation"])}',
            f'- Tuning route: {_md(render.tuning_route)}',
            f'- Logical command: {_md(" ".join((render.invocation.module, *render.invocation.arguments)))}',
            f'- Path variable bindings: {_md_json(render.invocation.variables)}',
            f'- Effective configuration: {_md_json(render.config)}',
            f'- Runtime identity: {_md_json(render.runtime)}',
            f'- Backend identity: {_md_json(render.backend)}', '',
            '#### Outputs', '',
        ))
        for output in render.outputs:
            rows.append(f'- {reference(output.file, "Open or download " + render.id + " " + output.kind)}; '
                        f'kind: {_md(output.kind)}; role: {_md(output.role)}; '
                        f'sample rate: {_md(output.sample_rate)}; frames: {_md(output.frames)}')
        rows.extend(('', '#### Evidence', ''))
        for evidence in render.evidence:
            rows.extend((f'- {_md(evidence.name)}: {_md(evidence.state)}. '
                         f'Reason: {_md(evidence.reason)}; method: {_md(evidence.method)}; '
                         f'observations: {_md_json(evidence.observations)}',))
            rows.extend('  - ' + reference(ref, 'Open ' + evidence.name + ' evidence') for ref in evidence.files)
        rows.append('')
    rows.extend((
        '## Evidence states and flattened control', '',
        '- passed / failed: the named method tested a bounded property, not general quality.',
        '- event_only: MIDI/control events were checked; audio-frequency accuracy was not measured.',
        '- unmeasured: no measurement is packaged; do not infer a result.',
        '- excluded: no claim is made. not_applicable: this check does not apply to this path.',
        '- admitted: the required implemented gates passed for that condition.',
        '- rejected_control: the flattened calibration counterexample is retained for contrast, '
        'not admitted as a positive render.', '',
        'The flattened control keeps the reference note pitches, velocities, channels and timing '
        'but zeros pitch-wheel values. Its audio is compared with the original 19-EDO targets, '
        'not retargeted to make it pass. See the recorded controlled_tuning and negative_control states.', '',
        '## Optional bridge', '',
        f'- Status: {_md(showcase.bridge.status)}',
        f'- Reason: {_md(showcase.bridge.reason)}',
        f'- Expected pin: {_md(showcase.bridge.expected_pin)}',
        f'- Install hint: {_md(showcase.bridge.install_hint)}', '',
        'An unavailable bridge has no demonstrated bridge audio. Native audio is not a substitute.', '',
    ))
    rows.extend('- ' + reference(ref, 'Open bridge output') for ref in showcase.bridge.outputs)
    rows.extend(('', '## Limitations and non-claims', ''))
    rows.extend(f'- {_md(item)}: no claim of {_md(item.replace("_", " "))}.' for item in showcase.limitations)
    rows.extend(('', '## Canonical records and sources', '',
                 '- ' + link('showcase.json', 'Open canonical showcase record'),
                 '- ' + link('manifest.json', 'Open archive inventory and hashes'), ''))
    for source in showcase.sources:
        rows.extend((f'### Source {_md(source.id)}', '', f'- Kind: {_md(source.kind)}',
                     f'- Identity: {_md_json(source.identity)}'))
        rows.extend('- ' + reference(ref, 'Open source ' + source.id) for ref in source.files)
        rows.append('')
    return ('\n'.join(rows)).encode('utf-8')


__all__ = ['render_legacy_readme_v2', 'render_legacy_index_v1']
