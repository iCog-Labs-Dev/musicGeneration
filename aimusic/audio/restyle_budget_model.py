"""Frozen canonical budget records; integer micro-USD avoids float overspend."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import hashlib
import math
from typing import Any, Mapping

from aimusic.audio.restyle_model import PricingEstimate, canonical_bytes

BUDGET_SCHEMA = "aimusic.audio.restyle-budget/1"


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha(value: str) -> None:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("budget identity must be lowercase SHA-256")


def integer(value: int, maximum: int, name: str) -> None:
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"invalid bounded {name}")


def micro_usd(value: float, *, ceiling: bool = True) -> int:
    if (isinstance(value, bool) or not isinstance(value, (float, int))
            or not math.isfinite(value) or not 0 <= value <= 1_000_000):
        raise ValueError("USD estimate must be finite and nonnegative")
    rounding = ROUND_CEILING if ceiling else ROUND_FLOOR
    return int((Decimal(str(value)) * 1_000_000).to_integral_value(rounding=rounding))


@dataclass(frozen=True)
class BudgetLimits:
    max_endpoint_calls: int
    max_micro_usd: int

    def __post_init__(self) -> None:
        integer(self.max_endpoint_calls, 10000, "call limit")
        integer(self.max_micro_usd, 1_000_000_000_000, "USD limit")

    @classmethod
    def from_usd(cls, calls: int, usd: float) -> BudgetLimits:
        return cls(calls, micro_usd(usd, ceiling=False))


@dataclass(frozen=True)
class NoChargeEvidence:
    """External verifier identity and exact provider evidence, never raw secrets."""

    attempt_sha256: str
    provider_evidence_sha256: str
    verifier_sha256: str

    def __post_init__(self) -> None:
        for value in asdict(self).values():
            sha(value)


@dataclass(frozen=True)
class BudgetReservation:
    request_sha256: str
    attempt_sha256: str
    price: PricingEstimate
    status: str = "reserved"
    result_sha256: str | None = None
    no_charge: NoChargeEvidence | None = None

    def __post_init__(self) -> None:
        sha(self.request_sha256)
        sha(self.attempt_sha256)
        if not isinstance(self.price, PricingEstimate):
            raise ValueError("reservation requires a pricing estimate")
        self.price.__post_init__()
        if self.status not in ("reserved", "succeeded", "failed"):
            raise ValueError("invalid reservation status")
        if (self.status == "reserved") != (self.result_sha256 is None):
            raise ValueError("only completed attempts bind a result")
        if self.result_sha256 is not None:
            sha(self.result_sha256)
        if self.no_charge is not None:
            self.no_charge.__post_init__()
            if self.no_charge.attempt_sha256 != self.attempt_sha256:
                raise ValueError("no-charge evidence belongs to another attempt")
            if self.status == "succeeded":
                raise ValueError("successful attempts cannot be refunded")

    @property
    def charge_micro_usd(self) -> int:
        return 0 if self.no_charge is not None else micro_usd(self.price.usd)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BudgetReservation:
        if set(data) != set(cls.__dataclass_fields__):
            raise ValueError("invalid budget reservation fields")
        return cls(data["request_sha256"], data["attempt_sha256"],
                   PricingEstimate(**data["price"]), data["status"], data["result_sha256"],
                   None if data["no_charge"] is None else NoChargeEvidence(**data["no_charge"]))


@dataclass(frozen=True)
class BudgetSnapshot:
    ledger_sha256: str
    limits: BudgetLimits
    reservations: tuple[BudgetReservation, ...] = ()

    def __post_init__(self) -> None:
        sha(self.ledger_sha256)
        self.limits.__post_init__()
        if not isinstance(self.reservations, tuple):
            raise ValueError("reservations must be immutable")
        for row in self.reservations:
            row.__post_init__()
        ids = [row.attempt_sha256 for row in self.reservations]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate reserved attempt")
        if self.calls_remaining < 0 or self.micro_usd_remaining < 0:
            raise ValueError("budget limits exceeded")

    @property
    def calls_used(self) -> int:
        # No-charge proof releases dollars, never the invocation count.
        return len(self.reservations)

    @property
    def charged_micro_usd(self) -> int:
        return sum(row.charge_micro_usd for row in self.reservations)

    @property
    def calls_remaining(self) -> int:
        return self.limits.max_endpoint_calls - self.calls_used

    @property
    def micro_usd_remaining(self) -> int:
        return self.limits.max_micro_usd - self.charged_micro_usd

    def to_dict(self) -> dict[str, Any]:
        return {"schema": BUDGET_SCHEMA, "ledger_sha256": self.ledger_sha256,
                "limits": asdict(self.limits),
                "reservations": [row.to_dict() for row in self.reservations],
                "calls_used": self.calls_used, "charged_micro_usd": self.charged_micro_usd,
                "calls_remaining": self.calls_remaining,
                "micro_usd_remaining": self.micro_usd_remaining}

    def canonical_bytes(self) -> bytes:
        return canonical_bytes(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BudgetSnapshot:
        value = cls(data["ledger_sha256"], BudgetLimits(**data["limits"]),
                    tuple(BudgetReservation.from_dict(row) for row in data["reservations"]))
        if canonical_bytes(value.to_dict()) != canonical_bytes(data):
            raise ValueError("budget snapshot totals or fields contradict reservations")
        return value
