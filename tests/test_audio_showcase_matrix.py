"""Fixed native showcase matrix; synthetic backends are never native evidence."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aimusic.audio.inputs import InputSnapshot
from aimusic.audio.render import registry
from aimusic.audio.showcase_matrix import (
    GROOVE_SPEC, ROLES, generate_base_conditions, generate_groove_conditions,
    generate_parity_conditions, native_config, prepare_inputs,
    select_fluidsynth_outputs,
)
from tests.test_audio_entry import _generate_package
from tests.test_audio_review_matrix import BACKEND


class TestShowcaseInputPreparation(unittest.TestCase):
    def inputs(self, root: Path) -> tuple[Path, Path, Path]:
        package = _generate_package(root / 'generated')
        soundfont = root / 'approved.sf2'
        soundfont.write_bytes(b'synthetic test asset; not a real SoundFont')
        license_file = root / 'LICENSE.txt'
        license_file.write_text('Approved synthetic test license record', encoding='utf-8')
        return package, soundfont, license_file

    def test_explicit_inputs_are_snapshotted_without_modifying_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            package, soundfont, license_file = self.inputs(root)
            originals = {path: path.read_bytes() for path in (*package.iterdir(),
                                                               soundfont, license_file)
                         if path.is_file()}
            work, archive = root / 'private-new', root / 'showcase.zip'
            with patch.dict('os.environ', {'AIMUSIC_SOUNDFONT': str(root / 'wrong.sf2')}):
                prepared = prepare_inputs(
                    work, archive=archive, package=package, soundfont=soundfont,
                    soundfont_license=license_file, asset_name='Synthetic approved asset',
                    approval_reference='local-test-approval',
                )
            prepared.verify()
            self.assertEqual(prepared.package_root, work / 'inputs/package')
            self.assertEqual(prepared.soundfont, work / 'inputs/soundfont/approved.sf2')
            self.assertEqual(prepared.soundfont_license, work / 'inputs/license/LICENSE.txt')
            self.assertFalse(archive.exists())
            self.assertEqual(prepared.asset.soundfont_sha256,
                             prepared.soundfont_snapshot.files[0].sha256)
            self.assertEqual(prepared.asset.soundfont_size, len(prepared.soundfont.read_bytes()))
            self.assertEqual(prepared.asset.license_sha256,
                             prepared.license_snapshot.files[0].sha256)
            self.assertEqual({path: path.read_bytes() for path in originals}, originals)
            self.assertEqual({path.name for path in (work / 'inputs/package').iterdir()},
                             {path.name for path in package.iterdir()})
            self.assertFalse(list(work.rglob('*.wav')))

    def test_missing_existing_and_aliasing_inputs_fail_before_success_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            package, soundfont, license_file = self.inputs(root)
            cases = (
                {'package': root / 'missing-package'},
                {'soundfont': root / 'missing.sf2'},
                {'soundfont_license': root / 'missing-license'},
                {'archive': package / 'showcase.zip'},
            )
            for index, changed in enumerate(cases):
                work, archive = root / f'work-{index}', root / f'out-{index}.zip'
                kwargs = {'archive': archive, 'package': package, 'soundfont': soundfont,
                          'soundfont_license': license_file, 'asset_name': 'Asset',
                          'approval_reference': 'approval', **changed}
                with self.subTest(changed=changed), self.assertRaises((OSError, ValueError)):
                    prepare_inputs(work, **kwargs)
                self.assertFalse(Path(kwargs['archive']).exists())
            existing_work = root / 'existing-work'
            existing_work.mkdir()
            with self.assertRaises(FileExistsError):
                prepare_inputs(existing_work, archive=root / 'fresh.zip', package=package,
                               soundfont=soundfont, soundfont_license=license_file,
                               asset_name='Asset', approval_reference='approval')
            existing_archive = root / 'existing.zip'
            existing_archive.write_bytes(b'keep')
            with self.assertRaises(FileExistsError):
                prepare_inputs(root / 'unused-work', archive=existing_archive, package=package,
                               soundfont=soundfont, soundfont_license=license_file,
                               asset_name='Asset', approval_reference='approval')
            self.assertEqual(existing_archive.read_bytes(), b'keep')

    def test_source_or_snapshot_mutation_is_detected(self):
        for target in ('package-source', 'soundfont-source', 'license-source', 'package-copy'):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                package, soundfont, license_file = self.inputs(root)
                prepared = prepare_inputs(
                    root / 'work', archive=root / 'showcase.zip', package=package,
                    soundfont=soundfont, soundfont_license=license_file,
                    asset_name='Asset', approval_reference='approval',
                )
                changed = {
                    'package-source': package / 'score.mid',
                    'soundfont-source': soundfont,
                    'license-source': license_file,
                    'package-copy': prepared.package_root / 'score.mid',
                }[target]
                changed.write_bytes(changed.read_bytes() + b'changed')
                with self.assertRaisesRegex(ValueError, 'changed'):
                    prepared.verify()
                self.assertFalse(prepared.archive.exists())

    def test_asset_mutation_between_identity_planning_and_capture_is_rejected(self):
        capture = InputSnapshot.capture
        for name in ('soundfont', 'license'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                package, soundfont, license_file = self.inputs(root)
                target = soundfont if name == 'soundfont' else license_file
                changed = False
                def interleave(source, directory, **kwargs):
                    nonlocal changed
                    if not changed:
                        target.write_bytes(b'changed before first snapshot')
                        changed = True
                    return capture(source, directory, **kwargs)
                with patch.object(InputSnapshot, 'capture', side_effect=interleave):
                    with self.assertRaisesRegex(ValueError, 'changed'):
                        prepare_inputs(root / 'work', archive=root / 'out.zip', package=package,
                                       soundfont=soundfont, soundfont_license=license_file,
                                       asset_name='Asset', approval_reference='approval')
                self.assertTrue(changed)
                self.assertFalse((root / 'out.zip').exists())


class TestControlledSourceFloors(TestShowcaseInputPreparation):
    def test_controlled_sources_reject_old_schema_and_drifted_composition_intent(self):
        from copy import deepcopy
        from aimusic.audio.demo_sources import build_source
        from aimusic.audio.showcase_matrix import _validate_controlled_source

        for name in ('fixture-12', 'reference-19', 'multitrack-19'):
            payload, intent = build_source(name)
            self.assertEqual(intent['schema'], 'aimusic.listening-sources/3')
            for mutation in ('schema', 'composition_id', 'scale_degree', 'logical_note_id', 'mapping'):
                bad = deepcopy(intent)
                if mutation == 'schema':
                    bad['schema'] = 'aimusic.listening-sources/2'
                elif mutation == 'composition_id':
                    bad['composition_id'] = 'f' * 64
                elif mutation == 'mapping':
                    bad['temperament_mapping']['scale_steps'][1] += 1
                else:
                    bad['notes'][-1][mutation] = 999
                with self.subTest(source=name, mutation=mutation), self.assertRaisesRegex(ValueError, 'source'):
                    _validate_controlled_source(payload, bad, name)

    def test_invalid_generated_midi_is_rejected_before_any_render(self):
        import io
        import mido
        from aimusic.audio.demo_sources import build_source
        from aimusic.audio.showcase_matrix import generate_tuning_conditions

        for name in ('reference-19', 'multitrack-19'):
            for mutation in ('short', 'sparse', 'zero-velocity', 'meter', 'ppqn', 'window'):
                if mutation == 'window' and name != 'reference-19':
                    continue

                def drift(source_name, *, seed=11):
                    payload, intent = build_source(source_name, seed=seed)
                    if source_name != name:
                        return payload, intent
                    midi = mido.MidiFile(file=io.BytesIO(payload))
                    if mutation == 'short':
                        for track in midi.tracks:
                            for msg in track:
                                msg.time //= 4
                    elif mutation == 'sparse':
                        for index, track in enumerate(midi.tracks[1:], 1):
                            kept = mido.MidiTrack()
                            tick = previous = 0
                            for msg in track:
                                tick += msg.time
                                if msg.type in ('note_on', 'note_off') and (index != 1 or tick > 720):
                                    continue
                                kept.append(msg.copy(time=tick - previous))
                                previous = tick
                            midi.tracks[index] = kept
                    elif mutation == 'zero-velocity':
                        for track in midi.tracks[1:]:
                            for msg in track:
                                if msg.type == 'note_on':
                                    msg.velocity = 0
                    elif mutation == 'meter':
                        next(m for m in midi.tracks[0] if m.type == 'time_signature').numerator = 3
                    elif mutation == 'ppqn':
                        midi.ticks_per_beat = 960
                    else:
                        intent['windows'][-1]['stop_sample'] = 10000000
                    output = io.BytesIO()
                    midi.save(file=output)
                    return output.getvalue(), intent

                with self.subTest(source=name, mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp).resolve()
                    package, soundfont, license_file = self.inputs(root)
                    prepared = prepare_inputs(root / 'work', archive=root / 'out.zip', package=package,
                                              soundfont=soundfont, soundfont_license=license_file,
                                              asset_name='Asset', approval_reference='approval')
                    # Both generated bytes and their digest agree: this must be a
                    # separate musical boundary check, not just hash validation.
                    with patch('aimusic.audio.demo_sources.build_source', side_effect=drift), patch(
                            'aimusic.audio.showcase_matrix.build_source', side_effect=drift), patch(
                            'aimusic.audio.showcase_matrix._run_context') as render:
                        with self.assertRaisesRegex(ValueError, 'controlled.*(bars|notes|timing|window)'):
                            generate_tuning_conditions(prepared)
                        render.assert_not_called()
                    self.assertFalse(prepared.archive.exists())
                    self.assertFalse(list(prepared.work_root.rglob('*.wav')))


class TestShowcaseBaseMatrix(TestShowcaseInputPreparation):
    def test_configs_force_every_role_disable_fallback_and_clear_simple_asset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            package, soundfont, license_file = self.inputs(root)
            prepared = prepare_inputs(root / 'work', archive=root / 'showcase.zip',
                                      package=package, soundfont=soundfont,
                                      soundfont_license=license_file, asset_name='Asset',
                                      approval_reference='approval')
            simple = native_config('simple', prepared)
            fluid = native_config('fluidsynth', prepared)
            for backend, config in (('simple', simple), ('fluidsynth', fluid)):
                self.assertEqual(config['render']['backend'], backend)
                self.assertFalse(config['render']['allow_simple_fallback'])
                self.assertFalse(config['render']['allow_environment_soundfont'])
                self.assertEqual(set(config['render']['routing']), set(ROLES))
                self.assertTrue(all(route == {'default': backend, 'microtonal': backend}
                                    for route in config['render']['routing'].values()))
                self.assertFalse(config['stages']['expressivization'])
            self.assertIsNone(simple['paths']['soundfont'])
            self.assertEqual(fluid['paths']['soundfont'], str(prepared.soundfont))

    def test_fixed_runs_ignore_valid_and_stale_ambient_soundfont_paths(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                registry._BACKENDS, {'fluidsynth': lambda asset: BACKEND}):
            root = Path(tmp).resolve()
            package, soundfont, license_file = self.inputs(root)
            for index, ambient in enumerate((soundfont, root / 'stale.sf2')):
                case = prepare_inputs(root / f'work-{index}', archive=root / f'showcase-{index}.zip',
                                      package=package, soundfont=soundfont,
                                      soundfont_license=license_file, asset_name='Asset',
                                      approval_reference='approval')
                with self.subTest(ambient=ambient), patch.dict(
                        'os.environ', {'AIMUSIC_SOUNDFONT': str(ambient)}):
                    runs = generate_base_conditions(case)
                    self.assertIsNone(runs['simple-12'].request.expected_asset_sha256)
                    self.assertEqual(runs['fluidsynth-12'].request.expected_asset_sha256,
                                     case.asset.soundfont_sha256)

    def test_simple_and_fluidsynth_fixture_runs_are_admitted_with_exact_identity(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                registry._BACKENDS, {'fluidsynth': lambda asset: BACKEND}):
            root = Path(tmp).resolve()
            package, soundfont, license_file = self.inputs(root)
            prepared = prepare_inputs(root / 'work', archive=root / 'showcase.zip',
                                      package=package, soundfont=soundfont,
                                      soundfont_license=license_file, asset_name='Asset',
                                      approval_reference='approval')
            runs = generate_base_conditions(prepared)
            self.assertEqual(tuple(runs), ('simple-12', 'fluidsynth-12'))
            for name, backend in (('simple-12', 'simple'),
                                  ('fluidsynth-12', 'fluidsynth')):
                candidate = runs[name].candidate
                candidate.render.require_admitted()
                self.assertEqual({renderer['requested_backend']
                                  for renderer in candidate.render.renderers}, {backend})
                self.assertEqual({renderer['effective_backend']
                                  for renderer in candidate.render.renderers}, {backend})
                self.assertTrue(all(renderer['fallback_reason'] is None
                                    for renderer in candidate.render.renderers))
                expected_asset = (None if backend == 'simple'
                                  else prepared.asset.soundfont_sha256)
                self.assertEqual({renderer['soundfont_sha256']
                                  for renderer in candidate.render.renderers}, {expected_asset})
                self.assertTrue(any(ref.path.endswith('/rough_mix.wav')
                                    for ref in candidate.media))
            prepared.verify()
            self.assertFalse(prepared.archive.exists())

    def test_package_and_exact_score_import_preserve_identity_and_reconciliation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                registry._BACKENDS, {'fluidsynth': lambda asset: BACKEND}):
            root = Path(tmp).resolve()
            package, soundfont, license_file = self.inputs(root)
            prepared = prepare_inputs(root / 'work', archive=root / 'showcase.zip',
                                      package=package, soundfont=soundfont,
                                      soundfont_license=license_file, asset_name='Asset',
                                      approval_reference='approval')
            runs = generate_parity_conditions(prepared)
            package_run = runs['package-12'].candidate
            imported_run = runs['imported-12'].candidate
            self.assertEqual(package_run.source.kind, 'render_package')
            self.assertEqual(imported_run.source.kind, 'imported_midi')
            self.assertEqual(package_run.source.identity['midi_sha256'],
                             imported_run.source.identity['midi_sha256'])
            self.assertEqual(package_run.render.effective_config,
                             imported_run.render.effective_config)
            self.assertFalse(package_run.render.effective_config['stages']['expressivization'])
            metrics = [{metric.name: metric.state for metric in run.render.metrics}
                       for run in (package_run, imported_run)]
            self.assertEqual(metrics[0]['reconciliation'], 'passed')
            self.assertEqual(metrics[1]['reconciliation'], 'not_applicable')
            self.assertNotIn('byte_identical_audio', metrics[0])
            self.assertNotIn('byte_identical_audio', metrics[1])
            for run in (package_run, imported_run):
                run.render.require_admitted()
            prepared.verify()

    def test_groove_modes_have_distinct_configs_and_recomputed_outputs(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                registry._BACKENDS, {'fluidsynth': lambda asset: BACKEND}):
            root = Path(tmp).resolve()
            package, soundfont, license_file = self.inputs(root)
            prepared = prepare_inputs(root / 'work', archive=root / 'showcase.zip',
                                      package=package, soundfont=soundfont,
                                      soundfont_license=license_file, asset_name='Asset',
                                      approval_reference='approval')
            runs = generate_groove_conditions(prepared)
            self.assertEqual(tuple(runs), ('groove-off', 'groove-on', 'light-cleanup'))
            configs = {name: run.candidate.render.to_dict()['effective_config']
                       for name, run in runs.items()}
            self.assertFalse(configs['groove-off']['stages']['expressivization'])
            self.assertTrue(configs['groove-on']['stages']['expressivization'])
            self.assertTrue(configs['light-cleanup']['stages']['expressivization'])
            self.assertEqual(configs['groove-on']['groove']['spec'], GROOVE_SPEC)
            self.assertEqual(configs['light-cleanup']['groove']['spec'], GROOVE_SPEC)
            self.assertFalse(configs['groove-on']['groove']['light_cleanup'])
            self.assertTrue(configs['light-cleanup']['groove']['light_cleanup'])
            self.assertEqual(len({run.candidate.render.sha256 for run in runs.values()}), 3)
            self.assertFalse((runs['groove-off'].output / 'source.expressive.mid').exists())
            for name in ('groove-on', 'light-cleanup'):
                run = runs[name]
                run.candidate.render.require_admitted()
                self.assertTrue((run.output / 'source.expressive.mid').is_file())
                self.assertTrue((run.output / 'source.expressive.mid.diff.json').is_file())
                reports = {ref.path for ref in run.candidate.render.reports}
                self.assertIn(f'renders/{name}/source.expressive.mid', reports)
                self.assertIn(f'renders/{name}/source.expressive.mid.diff.json', reports)
            prepared.verify()

    def test_exact_role_midi_stems_click_and_mix_are_selected_without_cache_walk(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                registry._BACKENDS, {'fluidsynth': lambda asset: BACKEND}):
            root = Path(tmp).resolve()
            package, soundfont, license_file = self.inputs(root)
            prepared = prepare_inputs(root / 'work', archive=root / 'showcase.zip',
                                      package=package, soundfont=soundfont,
                                      soundfont_license=license_file, asset_name='Asset',
                                      approval_reference='approval')
            run = generate_base_conditions(prepared)['fluidsynth-12']
            unrelated = run.output / 'stems/unrelated.cache'
            unrelated.write_bytes(b'must not be selected')
            selected = select_fluidsynth_outputs(prepared, run)
            self.assertEqual(len(selected), 10)
            self.assertEqual({row.kind for row in selected},
                             {'rough_mix', 'click', 'role_stem', 'isolated_midi'})
            for kind in ('role_stem', 'isolated_midi'):
                self.assertEqual({row.role for row in selected if row.kind == kind}, set(ROLES))
            self.assertNotIn(unrelated.relative_to(prepared.work_root).as_posix(),
                             {row.file.path for row in selected})
            self.assertTrue(all('/cache/' not in row.file.path for row in selected))
            for row in selected:
                row.file.read_verified(prepared.work_root)
            metrics = {metric.name: metric.state for metric in run.candidate.render.metrics}
            for gate in ('finite_audio', 'alignment', 'expected_signal',
                         'bounded_peak', 'events', 'routing'):
                self.assertEqual(metrics[gate], 'passed')

            role_index = run.output / 'stems/role_index.json'
            role_index.write_bytes(role_index.read_bytes() + b' ')
            with self.assertRaises(ValueError):
                select_fluidsynth_outputs(prepared, run)


if __name__ == '__main__':
    unittest.main()


class TestPrivateScratch(TestShowcaseInputPreparation):
    def test_nested_render_and_cache_hit_scratch_stay_under_private_parent(self):
        import os
        from aimusic.audio.orchestrator import Orchestrator
        if os.name == 'nt':
            self.skipTest('POSIX temporary-root alias regression')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            package, soundfont, license_file = self.inputs(root)
            prepared = prepare_inputs(root / 'work', archive=root / 'out.zip', package=package,
                                      soundfont=soundfont, soundfont_license=license_file,
                                      asset_name='Asset', approval_reference='approval')
            scratch = prepared.work_root / 'scratch'
            scratch.mkdir()
            alias = root / 'var-temp'
            alias.symlink_to(root, target_is_directory=True)
            config = native_config('simple', prepared)
            config['stages']['expressivization'] = True
            runner = Orchestrator(config, prepared.work_root / 'cache')
            temporary = tempfile.TemporaryDirectory
            created = []
            def track(*args, **kwargs):
                result = temporary(*args, **kwargs)
                if kwargs.get('prefix') in {'.audio-run-', '.stems-', 'aimusic-mix-', '.restore-', '.stage-'}:
                    created.append(Path(result.name))
                return result
            with patch.object(tempfile, 'tempdir', str(alias)), patch.object(tempfile, 'TemporaryDirectory', side_effect=track):
                for name in ('first', 'cached'):
                    runner.run(prepared.package_root / 'score.mid', output_dir=prepared.work_root / name,
                               scratch_parent=scratch)
            self.assertEqual(runner.cache_hits, {'analysis': 1, 'expressivization': 1, 'render': 1})
            self.assertTrue(created)
            self.assertTrue(all(path.is_relative_to(scratch) for path in created), created)
