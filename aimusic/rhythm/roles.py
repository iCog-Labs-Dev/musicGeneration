"""Instrument-role resolution for MIDI tracks.

Priority, highest first:

1. Explicit overrides (by track index or by track-name pattern).
2. Track-name labels such as "Kick", "Bass" or "Rhodes".
3. MIDI channel 10 (index 9) drums, mapped per note from the GM drum map.
4. General MIDI program families.
5. A pitch-range and polyphony fallback, used only when the file carries no
   program change for the track.
6. ``unknown``. An unresolved track is never treated as harmony.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Tuple

DRUM_ROLES: Tuple[str, ...] = ("kick", "snare", "hats", "ride", "cymbal", "tom", "perc")
PITCHED_ROLES: Tuple[str, ...] = ("bass", "guitar", "comping", "lead")
ROLES: Tuple[str, ...] = DRUM_ROLES + PITCHED_ROLES + ("unknown",)

# Marker for a track that holds a whole drum kit; the role is then chosen per note.
DRUM_KIT = "drum_kit"

DRUM_CHANNEL = 9

GM_DRUM_ROLES = {
    35: "kick", 36: "kick",
    37: "snare", 38: "snare", 39: "snare", 40: "snare",
    41: "tom", 43: "tom", 45: "tom", 47: "tom", 48: "tom", 50: "tom",
    42: "hats", 44: "hats", 46: "hats",
    49: "cymbal", 52: "cymbal", 55: "cymbal", 57: "cymbal",
    51: "ride", 53: "ride", 59: "ride",
}

_NAME_RULES: Tuple[Tuple["re.Pattern[str]", str], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), role)
    for pattern, role in (
        (r"\b(kick|bass[ _-]?drum|bd)\b", "kick"),
        (r"\b(snare|sd|rim[ _-]?shot)\b", "snare"),
        (r"(hi[ _-]?hat|\bhh\b|\bhats?\b)", "hats"),
        (r"\bride\b", "ride"),
        (r"\b(crash|cymbals?)\b", "cymbal"),
        (r"\btoms?\b", "tom"),
        (r"\b(drums?|kit|percussion)\b", DRUM_KIT),
        (r"\bbass\b", "bass"),
        (r"\b(guitar|gtr)\b", "guitar"),
        (r"\b(piano|keys?|keyboards?|organ|rhodes|wurli\w*|pad|comp(ing)?|chords?)\b", "comping"),
        (r"\b(lead|melody|vocals?|vox|sax\w*|trumpet|flute|violin|solo)\b", "lead"),
    )
)


@dataclass(frozen=True)
class RoleConfig:
    """Per-genre role policy. A low guitar and a bass can overlap in pitch, so
    the policy is explicit rather than guessed from range alone."""

    genre: Optional[str] = None
    guitar_as_comping: bool = False
    name_overrides: Tuple[Tuple[str, str], ...] = ()
    track_overrides: Tuple[Tuple[int, str], ...] = ()
    bass_max_median_pitch: int = 50
    lead_min_median_pitch: int = 60
    mono_polyphony_max: float = 1.3

    def __post_init__(self) -> None:
        for _, role in self.name_overrides + self.track_overrides:
            if role not in ROLES and role != DRUM_KIT:
                raise ValueError(f"Unknown role in override: {role!r}")

    @classmethod
    def for_genre(cls, genre: str) -> "RoleConfig":
        if genre == "fusion_jazz":
            return cls(genre=genre, guitar_as_comping=True)
        if genre == "progressive_rock":
            return cls(genre=genre, guitar_as_comping=False)
        raise ValueError(f"Unknown genre: {genre!r}")


@dataclass(frozen=True)
class TrackProfile:
    """What the resolver may look at for one (track, channel) pair."""

    index: int
    channel: int
    name: str
    program: Optional[int]
    median_pitch: float
    polyphony: float


def drum_role_for_pitch(pitch: int) -> str:
    return GM_DRUM_ROLES.get(pitch, "perc")


def _program_role(program: int) -> str:
    if program < 24:
        return "comping"
    if program < 32:
        return "guitar"
    if program < 40:
        return "bass"
    if program < 56:
        return "comping"
    if program < 88:
        return "lead"
    if program < 96:
        return "comping"
    return "unknown"


def _pitch_fallback(profile: TrackProfile, config: RoleConfig) -> str:
    if profile.polyphony >= config.mono_polyphony_max:
        return "comping"
    if profile.median_pitch <= config.bass_max_median_pitch:
        return "bass"
    if profile.median_pitch >= config.lead_min_median_pitch:
        return "lead"
    return "unknown"


def resolve_track_role(profile: TrackProfile, config: Optional[RoleConfig] = None) -> Tuple[str, str]:
    """Return ``(role, source)``. ``role`` may be ``DRUM_KIT``; pitched roles
    come from ``PITCHED_ROLES`` or are ``unknown``."""
    config = RoleConfig() if config is None else config
    for index, role in config.track_overrides:
        if index == profile.index:
            return role, "override"
    for pattern, role in config.name_overrides:
        if re.search(pattern, profile.name, re.IGNORECASE):
            return role, "override"

    if profile.channel == DRUM_CHANNEL:
        return DRUM_KIT, "channel"

    for rule, role in _NAME_RULES:
        if rule.search(profile.name):
            return _apply_genre(role, config), "name"

    if profile.program is not None:
        return _apply_genre(_program_role(profile.program), config), "program"

    return _apply_genre(_pitch_fallback(profile, config), config), "pitch"


def _apply_genre(role: str, config: RoleConfig) -> str:
    if role == "guitar" and config.guitar_as_comping:
        return "comping"
    return role
