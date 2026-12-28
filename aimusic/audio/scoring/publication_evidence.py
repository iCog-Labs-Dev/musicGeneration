"""Scoring seam for generic transaction-owned bounded byte verification."""
from aimusic.audio.publication import PinnedOutput
from aimusic.audio.publication_bytes import verify_owned_backend
from aimusic.audio.publication_records import FileIdentity


def verify_owned(root: PinnedOutput, name: str, identity: FileIdentity, digest: str, size: int) -> None:
    verify_owned_backend(root.backend, name, identity, digest, size)
