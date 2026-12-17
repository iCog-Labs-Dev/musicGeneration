import dataclasses
import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

from aimusic.scoring.tension import TENSION_MODEL_VERSION

DIAGNOSTICS_SCHEMA_VERSION = "0.2.0"



@dataclass(frozen=True)
class TimelineEvent:
    start_time: float
    end_time: float
    label: str


@dataclass
class StructuralDiagnostics:
    key_timeline: List[TimelineEvent] = field(default_factory=list)
    chord_timeline: List[TimelineEvent] = field(default_factory=list)
    role_timeline: List[TimelineEvent] = field(default_factory=list)
    groove_timeline: List[TimelineEvent] = field(default_factory=list)
    boundaries: List[float] = field(default_factory=list)
    tension_curve: List[Tuple[float, float]] = field(default_factory=list)
    target_tension_curve: List[Tuple[float, float]] = field(default_factory=list)
    tension_deviation: Dict[str, Any] = field(default_factory=dict)
    transition_diagnostics: List[Any] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        serialized_diags = []
        for d in self.transition_diagnostics:
            if hasattr(d, "to_dict") and callable(d.to_dict):
                serialized_diags.append(d.to_dict())
            elif dataclasses.is_dataclass(d) and not isinstance(d, type):
                serialized_diags.append(dataclasses.asdict(d))
            elif isinstance(d, dict):
                serialized_diags.append(d)
            else:
                serialized_diags.append(d)
        return {
            "key_timeline": [dataclasses.asdict(e) for e in self.key_timeline],
            "chord_timeline": [dataclasses.asdict(e) for e in self.chord_timeline],
            "role_timeline": [dataclasses.asdict(e) for e in self.role_timeline],
            "groove_timeline": [dataclasses.asdict(e) for e in self.groove_timeline],
            "boundaries": self.boundaries,
            "tension_curve": self.tension_curve,
            "target_tension_curve": self.target_tension_curve,
            "tension_deviation": self.tension_deviation,
            "transition_diagnostics": serialized_diags,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StructuralDiagnostics":
        from aimusic.planning.plans import TransitionDiagnostic
        raw_trans = data.get("transition_diagnostics", [])
        trans_diags = []
        for item in raw_trans:
            if isinstance(item, dict):
                trans_diags.append(TransitionDiagnostic.from_dict(item))
            elif isinstance(item, TransitionDiagnostic):
                trans_diags.append(item)
            else:
                trans_diags.append(item)
        return cls(
            key_timeline=[
                TimelineEvent(**e) if isinstance(e, dict) else e
                for e in data.get("key_timeline", [])
            ],
            chord_timeline=[
                TimelineEvent(**e) if isinstance(e, dict) else e
                for e in data.get("chord_timeline", [])
            ],
            role_timeline=[
                TimelineEvent(**e) if isinstance(e, dict) else e
                for e in data.get("role_timeline", [])
            ],
            groove_timeline=[
                TimelineEvent(**e) if isinstance(e, dict) else e
                for e in data.get("groove_timeline", [])
            ],
            boundaries=[float(b) for b in data.get("boundaries", [])],
            tension_curve=[(float(t), float(v)) for t, v in data.get("tension_curve", [])],
            target_tension_curve=[(float(t), float(v)) for t, v in data.get("target_tension_curve", [])],
            tension_deviation=dict(data.get("tension_deviation", {})),
            transition_diagnostics=trans_diags,
        )

@dataclass
class SBDiagnostics:
    """Record solver convergence, graph statistics, and memory settings."""

    iterations_run: int = 0
    converged: bool = False
    final_max_delta: float = 0.0
    layer_sizes: List[int] = field(default_factory=list)
    pruned_nodes: int = 0
    effective_entropy: float = 0.0
    sections: List[Dict[str, Any]] = field(default_factory=list)
    joins: List[Dict[str, Any]] = field(default_factory=list)
    memory_order: int | None = 1
    max_histories_per_state: int | None = None
    path_score: float | None = None

    @classmethod
    def from_solutions(cls, solutions: Sequence[Any]) -> "SBDiagnostics":
        """Aggregate independent solves, counting shared boundary layers once."""
        if not solutions:
            raise ValueError("At least one solution is required.")

        parts = [cls.from_solution(solution) for solution in solutions]
        layers = parts[0].layer_sizes + [
            size for part in parts[1:] for size in part.layer_sizes[1:]
        ]
        duplicate_entropy = sum(
            -sum(
                p * math.log(p)
                for p in solution.marginals.node_marginals_by_layer[0]
                if p > 0
            )
            for solution in solutions[1:]
            if solution.marginals
        )
        total_entropy = sum(
            part.effective_entropy * len(part.layer_sizes) for part in parts
        )
        orders = {part.memory_order for part in parts}
        quotas = {part.max_histories_per_state for part in parts}

        return cls(
            iterations_run=sum(part.iterations_run for part in parts),
            converged=all(part.converged for part in parts),
            final_max_delta=max(part.final_max_delta for part in parts),
            layer_sizes=layers,
            pruned_nodes=sum(part.pruned_nodes for part in parts),
            effective_entropy=(total_entropy - duplicate_entropy) / len(layers),
            memory_order=next(iter(orders)) if len(orders) == 1 else None,
            max_histories_per_state=next(iter(quotas)) if len(quotas) == 1 else None,
        )

    @classmethod
    def from_plan(cls, plan: Any) -> "SBDiagnostics":
        result = cls.from_solutions(plan.solutions)
        result.path_score = getattr(plan, "path_score", None)
        for section in getattr(plan, "section_results", ()):
            item = cls.from_solution(section.sb_solution).to_dict()
            item.update(dataclasses.asdict(section.section))
            item["rng_stream_id"] = section.rng_stream_id
            item["path_score"] = section.path_score
            item["path_mode"] = plan.diagnostics.path_mode
            resolution = getattr(section, "endpoint_resolution", None)
            if resolution is not None:
                item["endpoint_resolution"] = resolution.to_dict(
                    getattr(plan, "vocabularies", None)
                )
            result.sections.append(item)

        result.joins = [dataclasses.asdict(join) for join in getattr(plan, "joins", ())]
        return result

    @classmethod
    def from_solution(cls, solution: Any) -> "SBDiagnostics":
        """Extract diagnostics and the resolved configuration from one solve."""
        trace = solution.trace
        problem_diags = solution.problem.diagnostics
        sb_config = solution.problem.sb_config
        pruned = problem_diags.zero_outdegree_count + problem_diags.zero_indegree_count

        entropy = 0.0
        if solution.marginals and solution.marginals.node_marginals_by_layer:
            layer_entropies = [
                -sum(p * math.log(p) for p in layer_probs if p > 0.0)
                for layer_probs in solution.marginals.node_marginals_by_layer
            ]
            entropy = sum(layer_entropies) / len(layer_entropies)

        return cls(
            iterations_run=trace.iterations,
            converged=trace.converged,
            final_max_delta=trace.final_max_delta,
            layer_sizes=list(problem_diags.layer_sizes),
            pruned_nodes=pruned,
            effective_entropy=entropy,
            memory_order=sb_config.memory_order,
            max_histories_per_state=sb_config.max_histories_per_state,
        )

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SBDiagnostics":
        return cls(
            iterations_run=int(data.get("iterations_run", 0)),
            converged=bool(data.get("converged", False)),
            final_max_delta=float(data.get("final_max_delta", 0.0)),
            layer_sizes=list(data.get("layer_sizes", [])),
            pruned_nodes=int(data.get("pruned_nodes", 0)),
            effective_entropy=float(data.get("effective_entropy", 0.0)),
            sections=list(data.get("sections", [])),
            joins=list(data.get("joins", [])),
            memory_order=data.get("memory_order", 1),
            max_histories_per_state=data.get("max_histories_per_state"),
            path_score=data.get("path_score"),
        )

@dataclass(frozen=True)
class RunManifest:
    """Capture configuration and diagnostics for a generation run."""

    seed: int
    config_dump: Dict[str, Any]
    structural_stats: StructuralDiagnostics = field(default_factory=StructuralDiagnostics)
    sb_stats: SBDiagnostics = field(default_factory=SBDiagnostics)
    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = field(default_factory=time.time)
    version: str = DIAGNOSTICS_SCHEMA_VERSION
    tension_model_version: str = TENSION_MODEL_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "version": self.version,
            "tension_model_version": self.tension_model_version,
            "seed": self.seed,
            "config": self.config_dump,
            "structure": self.structural_stats.to_dict(),
            "sb_stats": self.sb_stats.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RunManifest":
        """Deserialize RunManifest, supporting new and legacy schemas."""
        struct_data = data.get("structure", {})
        if isinstance(struct_data, dict):
            structural_stats = StructuralDiagnostics.from_dict(struct_data)
        elif isinstance(struct_data, StructuralDiagnostics):
            structural_stats = struct_data
        else:
            structural_stats = StructuralDiagnostics()

        sb_data = data.get("sb_stats", {})
        if isinstance(sb_data, dict):
            sb_stats = SBDiagnostics.from_dict(sb_data)
        elif isinstance(sb_data, SBDiagnostics):
            sb_stats = sb_data
        else:
            sb_stats = SBDiagnostics()

        return cls(
            seed=int(data.get("seed", 0)),
            config_dump=dict(data.get("config", {})),
            structural_stats=structural_stats,
            sb_stats=sb_stats,
            run_id=str(data.get("run_id", uuid.uuid4())),
            timestamp=float(data.get("timestamp", time.time())),
            version=str(data.get("version", DIAGNOSTICS_SCHEMA_VERSION)),
            tension_model_version=str(data.get("tension_model_version", TENSION_MODEL_VERSION)),
        )
