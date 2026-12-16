from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Mapping, Sequence, Tuple

from aimusic.core.config import PriorFactorization, StyleConfig
from aimusic.core.core_types import BeatState
from aimusic.core.vocab import Vocabularies, build_default_vocabularies
from aimusic.ml.annotate import annotate_beat_grid_indexed
from aimusic.ml.midi_ingest import parse_midi_beats
from aimusic.scoring.priors import PriorQuery, TokenizedPriorQuery, build_prior_context

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

logger = logging.getLogger(__name__)


STREAM_FIELD_MAP: Mapping[str, tuple[str, str]] = {
    "meter": ("meter_id", "meter_id"),
    "beat_position": ("beat_position", "beat_position"),
    "boundary": ("boundary_level", "boundary_level"),
    "key": ("key_id", "key_id"),
    "chord": ("chord_id", "chord_id"),
    "role": ("role_id", "role_id"),
    "head": ("head_id", "head_id"),
    "groove": ("groove_id", "groove_id"),
}


def vocab_sizes_from_vocabularies(vocabularies: Vocabularies) -> dict[str, int]:
    return {
        "meter": len(vocabularies.meters),
        "beat_position": len(vocabularies.beat_positions),
        "boundary": len(vocabularies.boundaries),
        "key": len(vocabularies.keys),
        "chord": len(vocabularies.chords),
        "role": len(vocabularies.roles),
        "head": len(vocabularies.heads),
        "groove": len(vocabularies.grooves),
    }


def build_transition_examples(
    states: Sequence[BeatState],
    *,
    history_len: int = 1,
    future_hint_len: int = 0,
    genre: str | None = None,
) -> Tuple[PriorQuery, ...]:
    """Build causal corpus examples, optionally conditioned on the terminal beat."""
    if not isinstance(history_len, int) or isinstance(history_len, bool) or history_len < 1:
        raise ValueError("history_len must be a positive integer.")
    if type(future_hint_len) is not int or future_hint_len not in (0, 1):
        raise ValueError("future_hint_len must be 0 or 1 for terminal-only hints.")
    items = tuple(states)
    if len(items) < 2:
        return ()

    queries: list[PriorQuery] = []
    end_time = len(items) - 1
    for index in range(end_time):
        prev_state = items[index]
        next_state = items[index + 1]
        history_start = max(0, index + 1 - history_len)
        history = items[history_start : index + 1]
        # Omit an observed terminal label when it is the target of this query.
        future_hints = (items[-1],) if future_hint_len and index + 1 < end_time else ()
        queries.append(
            PriorQuery(
                prev_state=prev_state,
                next_state=next_state,
                time_index=index,
                context=build_prior_context(
                    prev_state,
                    time_index=index,
                    end_time=end_time,
                    history=history if history_len > 1 else None,
                    memory_order=history_len,
                    future_hints=future_hints,
                    genre=genre,
                ),
            )
        )
    return tuple(queries)


def examples_to_tokenized(
    queries: Sequence[PriorQuery],
    factorization: PriorFactorization = PriorFactorization.FACTORIZED,
) -> Tuple[TokenizedPriorQuery, ...]:
    return tuple(query.tokenize(factorization) for query in queries)


def corpus_file_examples(
    midi_path: Path,
    vocabularies: Vocabularies,
    *,
    edo: int = 12,
    history_len: int = 1,
    genre: str | None = None,
) -> tuple[int, tuple[PriorQuery, ...]]:
    indexed = annotate_beat_grid_indexed(parse_midi_beats(midi_path), vocabularies, edo=edo)
    examples: list[PriorQuery] = []
    group: list[BeatState] = []
    previous = -1
    for pulse, state in indexed:
        if pulse != previous + 1:
            examples.extend(build_transition_examples(group, history_len=history_len, genre=genre))
            group = []
        group.append(state)
        previous = pulse
    examples.extend(build_transition_examples(group, history_len=history_len, genre=genre))
    return len(indexed), tuple(examples)


def load_corpus_transitions(
    midi_dir: str | Path,
    style_config: StyleConfig,
    *,
    edo: int = 12,
    history_len: int = 1,
    progress: bool = True,
) -> Tuple[PriorQuery, ...]:
    """Load all MIDI files in a directory and extract transition queries."""
    root = Path(midi_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"MIDI directory not found: {root}")

    vocabularies = build_default_vocabularies(style_config, edo=edo)

    files = sorted(root.glob("**/*.mid")) + sorted(root.glob("**/*.midi"))
    total = len(files)
    logger.info("Scanning %d MIDI files under %s", total, root)

    if progress and tqdm is not None and total > 0:
        iterator = tqdm(
            files,
            desc="parse+annotate",
            unit="file",
            dynamic_ncols=True,
            mininterval=0.5,
        )
    else:
        iterator = iter(files)

    all_queries: list[PriorQuery] = []
    failed: list[tuple[Path, str]] = []
    t_start = time.monotonic()
    for midi_path in iterator:
        try:
            _, examples = corpus_file_examples(midi_path, vocabularies, edo=edo, history_len=history_len)
            all_queries.extend(examples)
        except Exception as exc:
            failed.append((midi_path, str(exc)))
            logger.warning("Failed to parse %s: %s", midi_path, exc)

    elapsed = time.monotonic() - t_start
    rate = total / elapsed if elapsed > 0 else 0.0
    logger.info(
        "Loaded %d transitions from %d files in %.2fs (%.1f files/s)%s",
        len(all_queries),
        total,
        elapsed,
        rate,
        f", {len(failed)} failed" if failed else "",
    )
    if failed and not progress:
        for path, err in failed[:10]:
            logger.warning("  failed: %s (%s)", path, err)
        if len(failed) > 10:
            logger.warning("  ... and %d more", len(failed) - 10)
    return tuple(all_queries)


def pack_tokenized_batch(
    queries: Sequence[TokenizedPriorQuery],
    vocab_sizes: Mapping[str, int],
):
    """Stack tokenized queries into JAX batch arrays for training and scoring."""
    try:
        import jax.numpy as jnp
    except ImportError as exc:
        raise ImportError("pack_tokenized_batch requires the optional [ml] extra.") from exc

    items = tuple(queries)
    if not items:
        raise ValueError("queries must not be empty.")

    packed: dict[str, object] = {"batch_size": len(items)}
    history_lengths = [len(item.history_tokens) for item in items]
    history_width = max(item.bos_padding + length for item, length in zip(items, history_lengths))
    future_width = max(len(item.future_hint_tokens) for item in items)
    packed["history_mask"] = jnp.array(
        [[False] * (history_width - length) + [True] * length for length in history_lengths],
        dtype=jnp.bool_,
    )
    packed["history_bos_mask"] = jnp.array(
        [
            [False] * (history_width - length - item.bos_padding)
            + [True] * item.bos_padding
            + [False] * length
            for item, length in zip(items, history_lengths)
        ],
        dtype=jnp.bool_,
    )
    packed["future_mask"] = jnp.array(
        [
            [True] * len(item.future_hint_tokens) + [False] * (future_width - len(item.future_hint_tokens))
            for item in items
        ],
        dtype=jnp.bool_,
    )

    for stream, (prev_field, next_field) in STREAM_FIELD_MAP.items():
        active = [stream in item.target_streams for item in items]
        prev_ids = [getattr(item.prev_event, prev_field) for item in items]
        next_ids = [getattr(item.next_event, next_field) for item in items]
        size = vocab_sizes[stream]
        for present, prev_id, next_id in zip(active, prev_ids, next_ids):
            if present and (prev_id >= size or next_id >= size):
                raise ValueError(f"{stream} token id is outside the model vocabulary of size {size}.")
        # Inactive indices are placeholders and never contribute to a score.
        packed[f"prev_{stream}"] = jnp.array([i if keep else 0 for i, keep in zip(prev_ids, active)], dtype=jnp.int32)
        packed[f"next_{stream}"] = jnp.array([i if keep else 0 for i, keep in zip(next_ids, active)], dtype=jnp.int32)
        packed[f"target_mask_{stream}"] = jnp.array(active, dtype=jnp.bool_)

        attr = f"{prev_field}s"
        hist_rows = []
        fut_rows = []
        for item in items:
            history_values = getattr(item.history_tokens, attr)
            future_values = getattr(item.future_hint_tokens, attr)
            hist_rows.append((0,) * (history_width - len(history_values)) + history_values)
            fut_rows.append(future_values + (0,) * (future_width - len(future_values)))
        packed[f"history_{stream}"] = jnp.array(hist_rows, dtype=jnp.int32)
        packed[f"future_{stream}"] = jnp.array(fut_rows, dtype=jnp.int32)

    packed["time_index"] = jnp.array([item.time_index for item in items], dtype=jnp.int32)
    packed["vocab_sizes"] = dict(vocab_sizes)
    return packed
