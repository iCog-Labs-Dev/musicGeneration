"""Readable showcase index contracts; generated from canonical records only."""
from __future__ import annotations

from dataclasses import replace
from html import unescape
from html.parser import HTMLParser
import re
import string
import unittest

from aimusic.audio.showcase_pages import render_readme
from tests.test_audio_showcase_model import example, invocation


class PageParser(HTMLParser):
    def __init__(self, data: bytes):
        super().__init__()
        self.tags: list[str] = []
        self.attributes: list[tuple[str, dict[str, str | None]]] = []
        self.text: list[str] = []
        self.feed(data.decode('utf-8'))

    def handle_starttag(self, tag: str,
                        attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        self.attributes.append((tag, dict(attrs)))

    def handle_data(self, data: str) -> None:
        self.text.append(data)


def markdown_links(data: bytes) -> set[str]:
    return set(re.findall(r'(?<!\\)\]\(([A-Za-z0-9][A-Za-z0-9._/-]*)\)', data.decode('utf-8')))


def literal_text(data: bytes) -> str:
    return unescape(re.sub(r'\\([' + re.escape(string.punctuation) + r'])', r'\1', data.decode('utf-8')))


class TestShowcasePages(unittest.TestCase):
    def test_markdown_is_deterministic_utf8_offline_without_active_content(self):
        showcase = example()
        first = render_readme(showcase)
        self.assertEqual(first, render_readme(showcase))
        self.assertTrue(first.startswith(b'# AIMusic MIDI-to-audio capability showcase\n'))
        self.assertTrue(first.endswith(b'\n'))
        self.assertEqual(first.decode('utf-8').encode('utf-8'), first)
        self.assertEqual(PageParser(first).tags, [])
        text = first.decode('utf-8')
        self.assertNotIn('://', text)
        self.assertNotIn('![', text)
        self.assertNotIn('autoplay', text.casefold())
        self.assertNotRegex(text, r'(?m)^\|.*\|$')
        headings = re.findall(r'^## (.+)$', text, re.MULTILINE)
        self.assertEqual(headings, ['Purpose', 'Prerequisites for a new render', 'Verify, extract, listen',
                                   'Tuning comparison', 'Condition summaries', 'Evidence states',
                                   'Canonical records and files'])
        for phrase in ('independently trusted SHA-256', 'before extraction', 'low volume',
                       'Markdown viewer', 'timing', 'cleanup', 'SoundFont',
                       'pitch-wheel', 'event-only', 'frequency', 'not a production-quality claim'):
            self.assertIn(phrase, literal_text(first))

    def test_manager_guide_budget_prerequisites_and_five_canonical_fields(self):
        showcase = example()
        page = render_readme(showcase)
        text = literal_text(page)
        self.assertLessEqual(len(page.decode('utf-8').split()), 1500)
        self.assertNotRegex(text, r'\{[^}]*\}|\[\s*\{')
        for phrase in ('SoundFont is an instrument sample bank', 'FluidSynth is the synthesizer',
                       'audio-render', 'fluidsynth --version', 'pip check', 'RenderPackage',
                       'verify --archive', '--expected-sha256', 'caller-supplied',
                       'I–IV–V–I', 'scale degrees', 'not the controlled tuning pair'):
            self.assertIn(phrase, text)
        sections = re.findall(r'^### ([^\n]+)\n(.*?)(?=^### |^## |\Z)', text, re.M | re.S)
        self.assertEqual([name for name, _ in sections], [c.id for c in showcase.conditions])
        for condition, (_, section) in zip(showcase.conditions, sections):
            self.assertEqual(re.findall(r'^- ([^:]+):', section, re.M),
                             ['How rendered', 'Demonstrates', 'Included because', 'Result', 'Principal limitation'])
            self.assertIn(condition.demonstrates, section)
            self.assertIn(condition.included_because, section)
            self.assertIn(condition.status, section)
            render = next(r for r in showcase.renders if r.id == condition.render_id)
            self.assertIn(next(o.file.path for o in render.outputs if o.kind == 'rough_mix'), section)
            self.assertIn(render.evidence[0].files[0].path, section)
        for omitted in ('Effective configuration:', 'Runtime identity:', 'observations:', 'Path variable bindings:'):
            self.assertNotIn(omitted, text)

    def test_prerequisites_probe_python_binding_and_native_load_without_audio(self):
        text = render_readme(example()).decode('utf-8')
        prerequisites = text.split('## Prerequisites for a new render', 1)[1].split('## ', 1)[0]
        self.assertIn('`python -m pip check`', prerequisites)
        self.assertIn('`python -c "import fluidsynth; synth = fluidsynth.Synth(); synth.delete()"`', prerequisites)
        self.assertIn('Python binding and native library', prerequisites)
        self.assertIn('without opening audio output', prerequisites)
        self.assertNotIn('.start(', prerequisites)

    def test_all_sources_outputs_evidence_and_canonical_records_have_relative_links(self):
        showcase = example()
        self.assertEqual(markdown_links(render_readme(showcase)),
                         {ref.path for ref in showcase.references()} | {'showcase.json', 'manifest.json'})

    def test_hostile_record_text_remains_literal_and_cannot_create_links_or_html(self):
        showcase = example()
        hostile = '# café ![image](https://evil.test/a) [link] `code` | > - + 1. **x** \\ &copy; <script>x</script>'
        asset = replace(showcase.asset, name=hostile)
        graph = replace(showcase, asset=asset, renders=tuple(
            replace(render, invocation=invocation(asset), evidence=tuple(
                replace(evidence, reason=hostile) for evidence in render.evidence))
            for render in showcase.renders))
        page = render_readme(graph)
        self.assertIn('# café', literal_text(page))
        self.assertLessEqual(len(page.decode('utf-8').split()), 1500)
        self.assertEqual(PageParser(page).tags, [])
        self.assertEqual(markdown_links(page), markdown_links(render_readme(showcase)))
        self.assertNotIn(b'![', page)
        self.assertNotIn(b'://', page)
        self.assertNotIn(b'<script>', page)
        self.assertNotIn(b'**x**', page)
        self.assertNotIn(b'`code`', page)

    def test_unvalidated_input_and_forged_unsafe_path_are_rejected(self):
        showcase = example()
        with self.assertRaises((TypeError, ValueError)):
            render_readme(showcase.to_dict())
        reference = showcase.sources[0].files[0]
        object.__setattr__(reference, 'path', 'https://evil.test/x')
        with self.assertRaises(ValueError):
            render_readme(showcase)


if __name__ == '__main__':
    unittest.main()
