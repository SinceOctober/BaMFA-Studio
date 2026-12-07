"""Typed, serialisable data structures for BaMFA Studio Schema v2.

This module is deliberately independent of Streamlit, NumPy, pandas and PyMC.
It describes a scientific model; it does not compile or sample that model.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any, Mapping

SCHEMA_VERSION = 2


class StringEnum(str, Enum):
    """String-valued enum with stable JSON representation."""

    def __str__(self) -> str:
        return self.value


class ModelKind(StringEnum):
    BAMFA = "bamfa"
    BAMEFA = "bamefa"


class QuantityKind(StringEnum):
    MASS = "mass"
    ENERGY = "energy"


class VariableRole(StringEnum):
    FLOW = "flow"
    STOCK_CHANGE = "stock_change"


class VariableStatus(StringEnum):
    LATENT = "latent"
    FIXED = "fixed"
    DERIVED = "derived"
    STRUCTURAL_ZERO = "structural_zero"


class SupportKind(StringEnum):
    REAL = "real"
    NONNEGATIVE = "nonnegative"
    POSITIVE = "positive"
    BOUNDED = "bounded"


class ObservationStatus(StringEnum):
    OBSERVED = "observed"
    MISSING = "missing"
    DISABLED = "disabled"


class ConstraintKind(StringEnum):
    MASS_BALANCE = "mass_balance"
    ENERGY_BALANCE = "energy_balance"
    OTHER = "other"


class PriorDisposition(StringEnum):
    USED = "used"
    IGNORED = "ignored"
    OVERRIDDEN = "overridden"
    INACTIVE = "inactive"


class NoiseDistribution(StringEnum):
    FIXED = "fixed"
    INVERSE_GAMMA = "inverse_gamma"


@dataclass(frozen=True)
class Support:
    """Mathematical support for one latent or fixed variable."""

    kind: SupportKind = SupportKind.REAL
    lower_bound: float | None = None
    upper_bound: float | None = None


@dataclass(frozen=True)
class Process:
    """An atomic physical process. Source numbering is provenance, not identity."""

    id: str
    name: str
    source_number: str | int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProcessGroup:
    """A named set of atomic processes; membership may overlap other groups."""

    id: str
    name: str
    member_process_ids: tuple[str, ...]
    source_references: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Variable:
    """A model quantity attached to a process or a directed process connection.

    Variable IDs are stable and independent of legacy matrix indices. Multiple
    variables may connect the same ordered process pair.
    """

    id: str
    quantity_kind: QuantityKind
    role: VariableRole
    unit: str
    support: Support = field(default_factory=Support)
    status: VariableStatus = VariableStatus.LATENT
    process_id: str | None = None
    source_process_id: str | None = None
    target_process_id: str | None = None
    material: str | None = None
    fixed_value: float | None = None
    expression_id: str | None = None
    source_references: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def mass_flow(
        cls,
        *,
        id: str,
        source_process_id: str,
        target_process_id: str,
        unit: str,
        **kwargs: Any,
    ) -> "Variable":
        return cls(
            id=id,
            quantity_kind=QuantityKind.MASS,
            role=VariableRole.FLOW,
            unit=unit,
            support=Support(SupportKind.NONNEGATIVE, lower_bound=0.0),
            source_process_id=source_process_id,
            target_process_id=target_process_id,
            **kwargs,
        )

    @classmethod
    def stock_change(
        cls, *, id: str, process_id: str, unit: str, **kwargs: Any
    ) -> "Variable":
        return cls(
            id=id,
            quantity_kind=QuantityKind.MASS,
            role=VariableRole.STOCK_CHANGE,
            unit=unit,
            support=Support(SupportKind.REAL),
            process_id=process_id,
            **kwargs,
        )


@dataclass(frozen=True)
class SourceRecord:
    """Traceable reference to an imported row, cell or other source record."""

    id: str
    source_file: str
    source_sha256: str | None = None
    worksheet: str | None = None
    physical_row: int | None = None
    source_identifier: str | None = None
    raw_values: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LinearTerm:
    variable_id: str
    coefficient: float = 1.0
    coefficient_unit: str | None = None


@dataclass(frozen=True)
class LinearExpression:
    """A linear expression: constant + sum(coefficient * variable)."""

    id: str
    terms: tuple[LinearTerm, ...]
    unit: str
    constant: float = 0.0
    label: str | None = None
    source_references: tuple[str, ...] = ()


@dataclass(frozen=True)
class RatioExpression:
    """A nonlinear quotient of two separately defined linear expressions."""

    id: str
    numerator_expression_id: str
    denominator_expression_id: str
    label: str | None = None
    source_references: tuple[str, ...] = ()


@dataclass(frozen=True)
class PriorSpecification:
    """Resolved prior parameters for one latent variable.

    ``scale`` is always a standard deviation. ``source_variance`` optionally
    preserves a variance supplied by an input file or legacy implementation.
    """

    id: str
    variable_id: str
    distribution: str
    location: float
    scale: float
    lower_bound: float | None = None
    upper_bound: float | None = None
    source: str = "user"
    source_record_ids: tuple[str, ...] = ()
    profile_id: str | None = None
    profile_version: str | None = None
    rule_id: str | None = None
    source_variance: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def variance(self) -> float:
        return self.scale * self.scale


@dataclass(frozen=True)
class PriorEvidence:
    """Raw prior evidence, before profile-specific resolution or allocation."""

    id: str
    source_record_id: str
    disposition: PriorDisposition
    target_variable_id: str | None = None
    target_expression_id: str | None = None
    quantity: float | None = None
    variance: float | None = None
    reason: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NoiseSpecification:
    """Resolved observation or constraint noise model.

    Hierarchical inverse-gamma noise is explicitly defined on the standard
    deviation, matching the audited PyMC implementations.
    """

    id: str
    target_ids: tuple[str, ...]
    target_kind: str  # "observation" or "constraint"
    distribution: NoiseDistribution
    scope: str = "per_observation"  # per_observation, shared, per_group
    fixed_sd: float | None = None
    alpha: float | None = None
    beta: float | None = None
    group_id: str | None = None
    random_quantity: str = "standard_deviation"
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Observation:
    """An observed, missing or disabled datum attached to an expression."""

    id: str
    expression_id: str
    value: float | None
    unit: str
    status: ObservationStatus = ObservationStatus.OBSERVED
    likelihood_distribution: str = "normal"
    noise_specification_id: str | None = None
    source_record_id: str | None = None
    label: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PhysicalConstraint:
    """A physical relation represented as an expression with a target value."""

    id: str
    expression_id: str
    target: float
    unit: str
    kind: ConstraintKind
    enabled: bool = True
    likelihood_distribution: str = "normal"
    noise_specification_id: str | None = None
    process_id: str | None = None
    label: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ResolvedModelParameters:
    """Versioned snapshot of all numerical prior and noise parameters."""

    profile_id: str
    profile_version: str
    priors: tuple[PriorSpecification, ...]
    noise_specifications: tuple[NoiseSpecification, ...] = ()
    compiler_version: str = "schema-v2-d04"
    model_fingerprint: str | None = None
    source_hashes: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SamplingConfig:
    """Numerical sampling settings, kept separate from scientific model rules."""

    id: str
    backend: str = "pymc"
    backend_version: str | None = None
    sampler: str = "nuts"
    seed: int = 2026
    chains: int = 4
    draws_per_chain: int = 1000
    tune_per_chain: int = 1000
    target_accept: float = 0.95
    max_treedepth: int | None = None
    cores: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ResultArtifact:
    """One file produced by an inference run, with an integrity hash."""

    kind: str
    path: str
    sha256: str
    media_type: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ResultManifest:
    """Metadata linking stored posterior artifacts to one exact model snapshot."""

    id: str
    model_fingerprint: str
    sampling_config_id: str
    variable_ids: tuple[str, ...]
    observation_ids: tuple[str, ...] = ()
    artifacts: tuple[ResultArtifact, ...] = ()
    created_at: str | None = None
    status: str = "current"  # current or stale
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Project:
    """Complete, editable scientific model description (not a v0.3 file)."""

    project_id: str
    name: str
    model_kind: ModelKind
    unit_system: str
    period: str
    processes: tuple[Process, ...]
    variables: tuple[Variable, ...]
    process_groups: tuple[ProcessGroup, ...] = ()
    linear_expressions: tuple[LinearExpression, ...] = ()
    ratio_expressions: tuple[RatioExpression, ...] = ()
    observations: tuple[Observation, ...] = ()
    constraints: tuple[PhysicalConstraint, ...] = ()
    source_records: tuple[SourceRecord, ...] = ()
    prior_evidence: tuple[PriorEvidence, ...] = ()
    resolved_parameters: ResolvedModelParameters | None = None
    sampling_configs: tuple[SamplingConfig, ...] = ()
    result_manifests: tuple[ResultManifest, ...] = ()
    profile_id: str = "native-bamfa"
    profile_version: str = "1.0.0"
    location: str | None = None
    materials: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


def to_primitive(value: Any) -> Any:
    """Convert schema objects to JSON-compatible primitives deterministically."""
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {f.name: to_primitive(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {str(k): to_primitive(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_primitive(v) for v in value]
    return value


def project_to_dict(project: Project) -> dict[str, Any]:
    """Serialise a Project without relying on pickle or third-party packages."""
    return to_primitive(project)


def _enum(enum_type: type[Enum], value: Any) -> Any:
    return value if isinstance(value, enum_type) else enum_type(value)


def project_from_dict(data: Mapping[str, Any]) -> Project:
    """Rebuild a Project from a Schema v2 mapping.

    This reader is intentionally strict about the declared Schema v2 shape.
    It is not the v0.3 ``model.json`` importer; migration is a separate task.
    """
    def support(raw: Mapping[str, Any] | None) -> Support:
        raw = raw or {}
        return Support(
            kind=_enum(SupportKind, raw.get("kind", "real")),
            lower_bound=raw.get("lower_bound"),
            upper_bound=raw.get("upper_bound"),
        )

    processes = tuple(Process(**p) for p in data.get("processes", ()))
    groups = tuple(
        ProcessGroup(
            **{**g, "member_process_ids": tuple(g.get("member_process_ids", ())),
               "source_references": tuple(g.get("source_references", ()))}
        )
        for g in data.get("process_groups", ())
    )
    variables = tuple(
        Variable(
            **{
                **v,
                "quantity_kind": _enum(QuantityKind, v["quantity_kind"]),
                "role": _enum(VariableRole, v["role"]),
                "status": _enum(VariableStatus, v.get("status", "latent")),
                "support": support(v.get("support")),
                "source_references": tuple(v.get("source_references", ())),
            }
        )
        for v in data.get("variables", ())
    )
    linear = tuple(
        LinearExpression(
            **{
                **e,
                "terms": tuple(LinearTerm(**t) for t in e.get("terms", ())),
                "source_references": tuple(e.get("source_references", ())),
            }
        )
        for e in data.get("linear_expressions", ())
    )
    ratios = tuple(
        RatioExpression(
            **{**e, "source_references": tuple(e.get("source_references", ()))}
        )
        for e in data.get("ratio_expressions", ())
    )
    observations = tuple(
        Observation(
            **{
                **o,
                "status": _enum(ObservationStatus, o.get("status", "observed")),
            }
        )
        for o in data.get("observations", ())
    )
    constraints = tuple(
        PhysicalConstraint(
            **{
                **c,
                "kind": _enum(ConstraintKind, c["kind"]),
            }
        )
        for c in data.get("constraints", ())
    )
    source_records = tuple(SourceRecord(**s) for s in data.get("source_records", ()))
    prior_evidence = tuple(
        PriorEvidence(
            **{
                **p,
                "disposition": _enum(PriorDisposition, p["disposition"]),
            }
        )
        for p in data.get("prior_evidence", ())
    )
    resolved_raw = data.get("resolved_parameters")
    resolved = None
    if resolved_raw is not None:
        priors = tuple(
            PriorSpecification(
                **{
                    **p,
                    "source_record_ids": tuple(p.get("source_record_ids", ())),
                }
            )
            for p in resolved_raw.get("priors", ())
        )
        noises = tuple(
            NoiseSpecification(
                **{
                    **n,
                    "target_ids": tuple(n.get("target_ids", ())),
                    "distribution": _enum(NoiseDistribution, n["distribution"]),
                }
            )
            for n in resolved_raw.get("noise_specifications", ())
        )
        resolved = ResolvedModelParameters(
            **{
                **resolved_raw,
                "priors": priors,
                "noise_specifications": noises,
            }
        )
    sampling_configs = tuple(SamplingConfig(**s) for s in data.get("sampling_configs", ()))
    result_manifests = tuple(
        ResultManifest(
            **{
                **r,
                "variable_ids": tuple(r.get("variable_ids", ())),
                "observation_ids": tuple(r.get("observation_ids", ())),
                "artifacts": tuple(ResultArtifact(**a) for a in r.get("artifacts", ())),
            }
        )
        for r in data.get("result_manifests", ())
    )
    return Project(
        project_id=data["project_id"],
        name=data["name"],
        model_kind=_enum(ModelKind, data["model_kind"]),
        unit_system=data["unit_system"],
        period=data["period"],
        processes=processes,
        variables=variables,
        process_groups=groups,
        linear_expressions=linear,
        ratio_expressions=ratios,
        observations=observations,
        constraints=constraints,
        source_records=source_records,
        prior_evidence=prior_evidence,
        resolved_parameters=resolved,
        sampling_configs=sampling_configs,
        result_manifests=result_manifests,
        profile_id=data.get("profile_id", "native-bamfa"),
        profile_version=data.get("profile_version", "1.0.0"),
        location=data.get("location"),
        materials=tuple(data.get("materials", ())),
        metadata=data.get("metadata", {}),
    )

__all__ = [
    "SCHEMA_VERSION",
    "ModelKind",
    "QuantityKind",
    "VariableRole",
    "VariableStatus",
    "SupportKind",
    "ObservationStatus",
    "ConstraintKind",
    "PriorDisposition",
    "NoiseDistribution",
    "Support",
    "Process",
    "ProcessGroup",
    "Variable",
    "SourceRecord",
    "LinearTerm",
    "LinearExpression",
    "RatioExpression",
    "PriorSpecification",
    "PriorEvidence",
    "NoiseSpecification",
    "Observation",
    "PhysicalConstraint",
    "ResolvedModelParameters",
    "SamplingConfig",
    "ResultArtifact",
    "ResultManifest",
    "Project",
    "to_primitive",
    "project_to_dict",
    "project_from_dict",
]
