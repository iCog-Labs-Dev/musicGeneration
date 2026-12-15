"""Concert pitch offsets, GM programs, pan and relative levels for fusion."""
from typing import NamedTuple


class Wind(NamedTuple):
    name: str
    program: int
    transpose: int
    pan: int
    level: float


TRIO = (
    Wind("Flute Solo", 73, 0, 40, 1.),
    Wind("Clarinet Solo", 71, 0, 85, .91),
    Wind("Alto Sax", 65, -12, 65, .86),
)
