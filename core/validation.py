"""Structured validation and actionable diagnostics for Schema v2 projects."""
from __future__ import annotations

import re
from dataclasses import dataclass
from math import isfinite
from typing import Iterable

from .schema import (
    ModelKind,
    NoiseDistribution,
    ObservationStatus,
    PriorDisposition,
    Project,
    QuantityKind,
    ResultManifest,
    SamplingConfig,
    SupportKind,
    VariableRole,
    VariableStatus,
)
from .profiles import ModelProfile, get_profile

_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9._:-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    code: str
    message: str
    path: str = ""
    entity_id: str | None = None
    recommendation: str | None = None

    def format(self) -> str:
        location = f" [{self.path}]" if self.path else ""
        action = f" Recommendation: {self.recommendation}" if self.recommendation else ""
        return f"{self.severity.upper()} {self.code}{location}: {self.message}{action}"


@dataclass(frozen=True)
class ValidationReport:
    issues: tuple[ValidationIssue, ...]

    @property
    def errors(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "error")

    @property
    def warnings(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "warning")

    @property
    def infos(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "info")

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def format(self) -> str:
        if not self.issues:
            return "Validation passed with no issues."
        return "\n".join(issue.format() for issue in self.issues)

    def raise_for_errors(self) -> None:
        if self.errors:
            raise ValueError(self.format())


def _finite_number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and isfinite(float(value))
    )


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _enum_value(value: object) -> object:
    return getattr(value, "value", value)


def validate_project(
    project: Project,
    *,
    profile: ModelProfile | None = None,
    inference_ready: bool = False,
) -> ValidationReport:
    """Validate a project without importing the inference or UI stack.

    Draft projects may contain latent variables without resolved priors and
    observations without resolved noise. Those are warnings in draft mode and
    errors in ``inference_ready`` mode.
    """
    issues: list[ValidationIssue] = []

    def add(
        severity: str,
        code: str,
        message: str,
        path: str = "",
        entity_id: str | None = None,
        recommendation: str | None = None,
    ) -> None:
        issues.append(ValidationIssue(severity, code, message, path, entity_id, recommendation))

    def check_id(value: object, path: str, entity_id: str | None = None) -> None:
        if not _nonempty(value) or not _ID_RE.fullmatch(str(value)):
            add("error", "id.invalid", "Use a stable ID beginning with a letter and containing only letters, numbers, '.', '_', ':' or '-'.", path, entity_id)

    def check_unit(value: object, path: str, entity_id: str | None = None) -> None:
        if not _nonempty(value) or len(str(value)) > 80:
            add("error", "unit.invalid", "A non-empty unit label of at most 80 characters is required.", path, entity_id)

    def check_finite(value: object, label: str, path: str, entity_id: str | None = None) -> None:
        if not _finite_number(value):
            add("error", "number.not_finite", f"{label} must be a finite number.", path, entity_id)

    if not isinstance(project, Project):
        add("error", "project.type", "Expected a Schema v2 Project object.", "project")
        return ValidationReport(tuple(issues))

    check_id(project.project_id, "project.project_id", project.project_id)
    if not _nonempty(project.name):
        add("error", "project.name", "Project name must not be empty.", "project.name")
    if _enum_value(project.model_kind) not in {"bamfa", "bamefa"}:
        add("error", "project.model_kind", "model_kind must be 'bamfa' or 'bamefa'.", "project.model_kind")
    if not _nonempty(project.unit_system):
        add("error", "project.unit_system", "Specify the model unit system; do not infer units from display labels.", "project.unit_system")
    if not _nonempty(project.period):
        add("error", "project.period", "Specify the accounting period.", "project.period")

    if profile is None:
        try:
            profile = get_profile(project.profile_id)
        except KeyError:
            add(
                "warning" if not inference_ready else "error",
                "profile.unregistered",
                f"Profile {project.profile_id!r} is not in the built-in profile registry.",
                "project.profile_id",
                recommendation="Supply the custom ModelProfile explicitly and preserve its version with the project.",
            )
    if profile is not None:
        if project.profile_id != profile.id:
            add("error", "profile.id_mismatch", "Project profile ID does not match the supplied ModelProfile.", "project.profile_id")
        if project.profile_version != profile.version:
            add("warning", "profile.version_mismatch", "Project and ModelProfile versions differ; resolved parameters must remain authoritative.", "project.profile_version")
        if project.model_kind == ModelKind.BAMFA and any(v.quantity_kind == QuantityKind.ENERGY for v in project.variables):
            add("error", "model_kind.energy_variable", "Energy variables require model_kind='bamefa'.", "project.model_kind")
        if not profile.ratio_likelihood_enabled:
            active_ratios = [o.id for o in project.observations if o.status == ObservationStatus.OBSERVED and o.expression_id in {r.id for r in project.ratio_expressions}]
            if active_ratios:
                add("warning", "profile.ratio_switch_off", "Observed ratio records exist, but this profile has the ratio likelihood disabled by default.", "project.observations", recommendation="Mark these observations disabled or explicitly select a profile variant with ratio likelihood enabled.")

    processes = {p.id: p for p in project.processes}
    groups = {g.id: g for g in project.process_groups}
    variables = {v.id: v for v in project.variables}
    linear = {e.id: e for e in project.linear_expressions}
    ratios = {r.id: r for r in project.ratio_expressions}
    observations = {o.id: o for o in project.observations}
    constraints = {c.id: c for c in project.constraints}
    source_records = {s.id: s for s in project.source_records}

    def check_unique(items: Iterable[object], collection: str) -> None:
        seen: set[str] = set()
        for item in items:
            item_id = getattr(item, "id", None)
            check_id(item_id, f"{collection}.{item_id}", str(item_id) if item_id is not None else None)
            if item_id in seen:
                add("error", "id.duplicate", f"Duplicate ID {item_id!r} in {collection}.", collection, str(item_id))
            seen.add(item_id)

    check_unique(project.processes, "processes")
    check_unique(project.process_groups, "process_groups")
    check_unique(project.variables, "variables")
    check_unique(project.linear_expressions, "linear_expressions")
    check_unique(project.ratio_expressions, "ratio_expressions")
    check_unique(project.observations, "observations")
    check_unique(project.constraints, "constraints")
    check_unique(project.source_records, "source_records")

    if not project.processes:
        add("error", "process.none", "At least one atomic process is required.", "project.processes")

    for process in project.processes:
        if not _nonempty(process.name):
            add("error", "process.name", "Process name must not be empty.", f"processes.{process.id}.name", process.id)

    for group in project.process_groups:
        path = f"process_groups.{group.id}"
        if not _nonempty(group.name):
            add("error", "group.name", "Process group name must not be empty.", path, group.id)
        if not group.member_process_ids:
            add("error", "group.empty", "A process group must contain at least one atomic process.", path, group.id)
        if len(set(group.member_process_ids)) != len(group.member_process_ids):
            add("error", "group.duplicate_member", "A process group cannot list the same atomic process twice.", path, group.id)
        for member_id in group.member_process_ids:
            if member_id not in processes:
                add("error", "group.unknown_member", f"Unknown member process {member_id!r}.", path, group.id)
        for source_id in group.source_references:
            if source_id not in source_records:
                add("error", "group.unknown_source", f"Unknown source record {source_id!r}.", path, group.id)

    membership: dict[str, list[str]] = {}
    for group in project.process_groups:
        for member_id in group.member_process_ids:
            membership.setdefault(member_id, []).append(group.id)
    overlapping = {member: group_ids for member, group_ids in membership.items() if len(group_ids) > 1}
    if overlapping:
        add(
            "info",
            "group.overlap_supported",
            f"{len(overlapping)} atomic processes belong to more than one group; overlapping membership is retained.",
            "project.process_groups",
        )

    for variable in project.variables:
        path = f"variables.{variable.id}"
        check_unit(variable.unit, f"{path}.unit", variable.id)
        role = _enum_value(variable.role)
        status = _enum_value(variable.status)
        quantity_kind = _enum_value(variable.quantity_kind)
        support_kind = _enum_value(variable.support.kind)
        if role == "flow":
            if variable.process_id is not None:
                add("error", "variable.flow_process_id", "A flow uses source_process_id and target_process_id, not process_id.", path, variable.id)
            for endpoint in (variable.source_process_id, variable.target_process_id):
                if endpoint not in processes:
                    add("error", "variable.unknown_endpoint", f"Flow endpoint {endpoint!r} does not exist.", path, variable.id)
            if quantity_kind == "mass" and support_kind not in {"nonnegative", "positive"}:
                add("error", "variable.mass_flow_support", "Mass flows must have non-negative or positive support.", f"{path}.support", variable.id)
        elif role == "stock_change":
            if variable.process_id not in processes:
                add("error", "variable.unknown_process", f"Stock change process {variable.process_id!r} does not exist.", path, variable.id)
            if variable.source_process_id is not None or variable.target_process_id is not None:
                add("error", "variable.stock_endpoints", "A stock change belongs to one process and must not have flow endpoints.", path, variable.id)
        else:
            add("error", "variable.role", f"Unsupported variable role {role!r}.", path, variable.id)

        for source_id in variable.source_references:
            if source_id not in source_records:
                add("error", "variable.unknown_source", f"Unknown source record {source_id!r}.", path, variable.id)

        if quantity_kind not in {"mass", "energy"}:
            add("error", "variable.quantity_kind", f"Unsupported quantity kind {quantity_kind!r}.", path, variable.id)
        if project.model_kind == ModelKind.BAMFA and quantity_kind == "energy":
            add("error", "variable.energy_in_bamfa", "Energy quantities are not permitted in a mass-only BaMFA project.", path, variable.id)

        if support_kind not in {"real", "nonnegative", "positive", "bounded"}:
            add("error", "support.kind", f"Unsupported support kind {support_kind!r}.", f"{path}.support", variable.id)
        lower, upper = variable.support.lower_bound, variable.support.upper_bound
        if lower is not None:
            check_finite(lower, "Lower support bound", f"{path}.support.lower_bound", variable.id)
        if upper is not None:
            check_finite(upper, "Upper support bound", f"{path}.support.upper_bound", variable.id)
        if support_kind == "bounded" and (lower is None or upper is None or not _finite_number(lower) or not _finite_number(upper) or float(lower) >= float(upper)):
            add("error", "support.bounds", "Bounded support requires finite lower and upper bounds with lower < upper.", f"{path}.support", variable.id)
        if support_kind == "nonnegative" and lower is not None and _finite_number(lower) and float(lower) < 0:
            add("error", "support.nonnegative_lower", "Non-negative support cannot have a negative lower bound.", f"{path}.support", variable.id)
        if support_kind == "positive" and lower is not None and _finite_number(lower) and float(lower) < 0:
            add("error", "support.positive_lower", "Positive support cannot have a negative lower bound.", f"{path}.support", variable.id)

        if status == "latent":
            if variable.fixed_value is not None or variable.expression_id is not None:
                add("error", "variable.latent_payload", "A latent variable cannot also have a fixed value or derived expression.", path, variable.id)
        elif status == "fixed":
            if variable.fixed_value is None or not _finite_number(variable.fixed_value):
                add("error", "variable.fixed_value", "A fixed variable requires a finite fixed_value.", path, variable.id)
            if variable.expression_id is not None:
                add("error", "variable.fixed_expression", "A fixed variable cannot also reference a derived expression.", path, variable.id)
        elif status == "structural_zero":
            if variable.fixed_value != 0:
                add("error", "variable.structural_zero_value", "A structural zero must have fixed_value exactly equal to zero.", path, variable.id)
            if variable.expression_id is not None:
                add("error", "variable.structural_zero_expression", "A structural zero cannot be defined by a derived expression.", path, variable.id)
        elif status == "derived":
            if not variable.expression_id:
                add("error", "variable.derived_expression", "A derived variable requires an expression_id.", path, variable.id)
            if variable.fixed_value is not None:
                add("error", "variable.derived_fixed_value", "A derived variable cannot also have a fixed_value.", path, variable.id)
        else:
            add("error", "variable.status", f"Unsupported variable status {status!r}.", path, variable.id)

        if variable.fixed_value is not None and _finite_number(variable.fixed_value):
            value = float(variable.fixed_value)
            if support_kind == "nonnegative" and value < 0:
                add("error", "variable.fixed_outside_support", "Fixed value is below the non-negative support.", path, variable.id)
            if support_kind == "positive" and value <= 0:
                add("error", "variable.fixed_outside_support", "Fixed value must be strictly positive.", path, variable.id)
            if support_kind == "bounded" and lower is not None and upper is not None and not (float(lower) <= value <= float(upper)):
                add("error", "variable.fixed_outside_support", "Fixed value lies outside its bounded support.", path, variable.id)

    all_expression_ids = set(linear) | set(ratios)
    if len(all_expression_ids) != len(linear) + len(ratios):
        add("error", "expression.id_collision", "Linear and ratio expressions must have globally unique IDs.", "project.expressions")

    for expression in project.linear_expressions:
        path = f"linear_expressions.{expression.id}"
        check_unit(expression.unit, f"{path}.unit", expression.id)
        check_finite(expression.constant, "Expression constant", f"{path}.constant", expression.id)
        seen_terms: set[str] = set()
        for index, term in enumerate(expression.terms):
            if term.variable_id not in variables:
                add("error", "expression.unknown_variable", f"Unknown variable {term.variable_id!r}.", f"{path}.terms[{index}]", expression.id)
            check_finite(term.coefficient, "Expression coefficient", f"{path}.terms[{index}].coefficient", expression.id)
            if term.variable_id in seen_terms:
                add("warning", "expression.repeated_term", f"Variable {term.variable_id!r} occurs more than once; coefficients must be summed by the compiler.", path, expression.id, "Canonicalise repeated terms before matrix compilation.")
            seen_terms.add(term.variable_id)
            variable = variables.get(term.variable_id)
            if variable and variable.unit != expression.unit and not _nonempty(term.coefficient_unit):
                add("warning", "unit.expression_conversion", f"Variable {variable.id!r} uses {variable.unit!r}, but expression uses {expression.unit!r}.", path, expression.id, "Record the coefficient unit for the conversion, for example a fixed specific enthalpy.")
            if term.coefficient_unit is not None and not _nonempty(term.coefficient_unit):
                add("error", "unit.coefficient_unit", "A supplied coefficient unit must not be empty.", f"{path}.terms[{index}].coefficient_unit", expression.id)
        for source_id in expression.source_references:
            if source_id not in source_records:
                add("error", "expression.unknown_source", f"Unknown source record {source_id!r}.", path, expression.id)

    for variable in project.variables:
        if _enum_value(variable.status) == "derived" and variable.expression_id not in linear:
            add("error", "variable.unknown_expression", f"Derived variable references unknown linear expression {variable.expression_id!r}.", f"variables.{variable.id}", variable.id)

    # Derived variables form a dependency graph; cycles cannot be evaluated.
    derived_graph: dict[str, set[str]] = {}
    for variable in project.variables:
        if _enum_value(variable.status) == "derived" and variable.expression_id in linear:
            dependencies = {
                term.variable_id
                for term in linear[variable.expression_id].terms
                if term.variable_id in variables and _enum_value(variables[term.variable_id].status) == "derived"
            }
            derived_graph[variable.id] = dependencies
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit_derived(variable_id: str, trail: tuple[str, ...] = ()) -> None:
        if variable_id in visiting:
            cycle = " -> ".join(trail + (variable_id,))
            add("error", "variable.derived_cycle", f"Derived-variable dependency cycle detected: {cycle}.", f"variables.{variable_id}", variable_id)
            return
        if variable_id in visited:
            return
        visiting.add(variable_id)
        for dependency in derived_graph.get(variable_id, ()):
            visit_derived(dependency, trail + (variable_id,))
        visiting.remove(variable_id)
        visited.add(variable_id)

    for derived_id in derived_graph:
        visit_derived(derived_id)

    for ratio in project.ratio_expressions:
        path = f"ratio_expressions.{ratio.id}"
        for source_id in ratio.source_references:
            if source_id not in source_records:
                add("error", "ratio.unknown_source", f"Unknown source record {source_id!r}.", path, ratio.id)
        numerator = linear.get(ratio.numerator_expression_id)
        denominator = linear.get(ratio.denominator_expression_id)
        if numerator is None:
            add("error", "ratio.unknown_numerator", f"Unknown numerator expression {ratio.numerator_expression_id!r}.", path, ratio.id)
        if denominator is None:
            add("error", "ratio.unknown_denominator", f"Unknown denominator expression {ratio.denominator_expression_id!r}.", path, ratio.id)
        if numerator is not None and denominator is not None and numerator.unit != denominator.unit:
            add("error", "ratio.unit_mismatch", f"Numerator unit {numerator.unit!r} and denominator unit {denominator.unit!r} are incompatible.", path, ratio.id, "Convert both expressions to the same unit before forming the ratio.")
        if denominator is not None:
            possible_nonzero = bool(denominator.terms) or denominator.constant != 0.0
            if not possible_nonzero:
                add("error", "ratio.zero_denominator", "Denominator expression is identically zero.", path, ratio.id, "Correct the denominator expression; no numerical epsilon will be inserted.")
            elif all(
                variables.get(term.variable_id) is not None
                and _enum_value(variables[term.variable_id].status) == "structural_zero"
                for term in denominator.terms
            ) and denominator.constant == 0.0:
                add("error", "ratio.structural_zero_denominator", "All denominator terms are structural zeros.", path, ratio.id, "Revise the denominator definition or mark the ratio unavailable.")

    missing_observation_noise: list[str] = []
    for observation in project.observations:
        path = f"observations.{observation.id}"
        check_unit(observation.unit, f"{path}.unit", observation.id)
        if observation.expression_id not in all_expression_ids:
            add("error", "observation.unknown_expression", f"Unknown expression {observation.expression_id!r}.", path, observation.id)
        else:
            expression_unit = linear[observation.expression_id].unit if observation.expression_id in linear else "1"
            if expression_unit != observation.unit:
                add("error", "observation.unit_mismatch", f"Observation unit {observation.unit!r} does not match expression unit {expression_unit!r}.", path, observation.id, "Apply and record an explicit unit conversion before inference.")
        if observation.source_record_id is not None and observation.source_record_id not in source_records:
            add("error", "observation.unknown_source", f"Unknown source record {observation.source_record_id!r}.", path, observation.id)
        status = _enum_value(observation.status)
        if status not in {"observed", "missing", "disabled"}:
            add("error", "observation.status", f"Unsupported observation status {status!r}.", path, observation.id)
        if status == "observed":
            if observation.value is None or not _finite_number(observation.value):
                add("error", "observation.value", "An observed datum requires a finite numeric value; zero is valid.", path, observation.id)
            if not observation.noise_specification_id:
                if inference_ready:
                    add("error", "observation.noise_missing", "No resolved noise specification is attached.", path, observation.id, "Resolve an explicit fixed or hierarchical SD before inference.")
                else:
                    missing_observation_noise.append(observation.id)
        elif status == "missing":
            if observation.value is not None:
                add("error", "observation.missing_has_value", "A missing observation must have value=None; numeric zero is an observed value.", path, observation.id)
            if observation.noise_specification_id is not None:
                add("warning", "observation.missing_noise", "A missing observation has a noise specification that will not be used.", path, observation.id)
        elif status == "disabled":
            if observation.value is not None and not _finite_number(observation.value):
                add("error", "observation.disabled_value", "A retained disabled value must be finite or None.", path, observation.id)
        if observation.likelihood_distribution not in {"normal", "truncated_normal"}:
            add("error", "observation.likelihood", f"Unsupported likelihood distribution {observation.likelihood_distribution!r}.", path, observation.id)

    if missing_observation_noise:
        add("warning", "observation.noise_missing_summary", f"{len(missing_observation_noise)} observed rows have no resolved noise specification; first IDs: {', '.join(missing_observation_noise[:8])}.", "project.observations", recommendation="Resolve observation SD rules in the selected ModelProfile or specify them explicitly.")

    missing_constraint_noise: list[str] = []
    for constraint in project.constraints:
        path = f"constraints.{constraint.id}"
        check_unit(constraint.unit, f"{path}.unit", constraint.id)
        check_finite(constraint.target, "Constraint target", f"{path}.target", constraint.id)
        expression = linear.get(constraint.expression_id)
        if expression is None:
            add("error", "constraint.unknown_expression", f"Unknown linear expression {constraint.expression_id!r}.", path, constraint.id)
        kind = _enum_value(constraint.kind)
        if kind in {"mass_balance", "energy_balance"} and constraint.process_id not in processes:
            add("error", "constraint.process_missing", "A process balance requires a valid process_id.", path, constraint.id)
        if expression is not None:
            if expression.unit != constraint.unit:
                add("error", "constraint.unit_mismatch", f"Constraint unit {constraint.unit!r} does not match expression unit {expression.unit!r}.", path, constraint.id, "Use one model unit or add an explicit conversion expression.")
            expected_kind = "mass" if kind == "mass_balance" else "energy" if kind == "energy_balance" else None
            if expected_kind:
                wrong = [term.variable_id for term in expression.terms if term.variable_id in variables and _enum_value(variables[term.variable_id].quantity_kind) != expected_kind]
                if wrong:
                    add("error", "constraint.quantity_kind", f"{kind} expression contains variables of the wrong quantity kind: {', '.join(wrong[:5])}.", path, constraint.id)
        if constraint.enabled and not constraint.noise_specification_id:
            if inference_ready:
                add("error", "constraint.noise_missing", "Enabled constraint has no resolved noise specification.", path, constraint.id, "Resolve a fixed or hierarchical SD for this constraint.")
            else:
                missing_constraint_noise.append(constraint.id)
        if constraint.likelihood_distribution not in {"normal", "truncated_normal"}:
            add("error", "constraint.likelihood", f"Unsupported constraint likelihood {constraint.likelihood_distribution!r}.", path, constraint.id)

    if missing_constraint_noise:
        add("warning", "constraint.noise_missing_summary", f"{len(missing_constraint_noise)} enabled constraints have no resolved noise specification; first IDs: {', '.join(missing_constraint_noise[:8])}.", "project.constraints", recommendation="Resolve fixed or hierarchical balance noise in the selected ModelProfile.")

    for source in project.source_records:
        path = f"source_records.{source.id}"
        if not _nonempty(source.source_file):
            add("error", "source.file_missing", "Source file name is required.", path, source.id)
        if source.source_sha256 is not None and not _SHA256_RE.fullmatch(source.source_sha256):
            add("error", "source.hash_invalid", "Source SHA-256 must contain 64 lowercase hexadecimal characters.", path, source.id)
        if source.physical_row is not None and (type(source.physical_row) is not int or source.physical_row < 1):
            add("error", "source.row_invalid", "Physical source row must be a positive integer.", path, source.id)

    prior_evidence_ids: set[str] = set()
    for evidence in project.prior_evidence:
        path = f"prior_evidence.{evidence.id}"
        check_id(evidence.id, path, evidence.id)
        if evidence.id in prior_evidence_ids:
            add("error", "prior_evidence.duplicate_id", f"Duplicate prior evidence ID {evidence.id!r}.", path, evidence.id)
        prior_evidence_ids.add(evidence.id)
        if evidence.source_record_id not in source_records:
            add("error", "prior_evidence.unknown_source", f"Unknown source record {evidence.source_record_id!r}.", path, evidence.id)
        if (evidence.target_variable_id is None) == (evidence.target_expression_id is None):
            add("error", "prior_evidence.target", "Prior evidence must target exactly one variable or one aggregate expression.", path, evidence.id)
        if evidence.target_variable_id is not None and evidence.target_variable_id not in variables:
            add("error", "prior_evidence.unknown_variable", f"Unknown target variable {evidence.target_variable_id!r}.", path, evidence.id)
        if evidence.target_expression_id is not None and evidence.target_expression_id not in linear:
            add("error", "prior_evidence.unknown_expression", f"Unknown target expression {evidence.target_expression_id!r}.", path, evidence.id)
        if evidence.quantity is not None:
            check_finite(evidence.quantity, "Prior evidence quantity", f"{path}.quantity", evidence.id)
        if evidence.variance is not None and (not _finite_number(evidence.variance) or float(evidence.variance) <= 0):
            add("error", "prior_evidence.variance", "Prior evidence variance must be finite and positive.", f"{path}.variance", evidence.id)
        if _enum_value(evidence.disposition) not in {v.value for v in PriorDisposition}:
            add("error", "prior_evidence.disposition", "Unsupported prior evidence disposition.", path, evidence.id)

    sampling_config_by_id: dict[str, SamplingConfig] = {}
    for config in project.sampling_configs:
        path = f"sampling_configs.{config.id}"
        check_id(config.id, path, config.id)
        if config.id in sampling_config_by_id:
            add("error", "sampling.duplicate_id", f"Duplicate sampling configuration ID {config.id!r}.", path, config.id)
        sampling_config_by_id[config.id] = config
        if not _nonempty(config.backend) or not _nonempty(config.sampler):
            add("error", "sampling.backend", "Sampling backend and sampler names must be non-empty.", path, config.id)
        if type(config.seed) is not int or config.seed < 0:
            add("error", "sampling.seed", "Sampling seed must be a non-negative integer.", f"{path}.seed", config.id)
        for field_name in ("chains", "draws_per_chain", "tune_per_chain"):
            value = getattr(config, field_name)
            if type(value) is not int or value < 1:
                add("error", "sampling.iterations", f"{field_name} must be a positive integer.", f"{path}.{field_name}", config.id)
        if not _finite_number(config.target_accept) or not 0.0 < float(config.target_accept) < 1.0:
            add("error", "sampling.target_accept", "target_accept must be strictly between zero and one.", f"{path}.target_accept", config.id)
        if config.max_treedepth is not None and (type(config.max_treedepth) is not int or config.max_treedepth < 1):
            add("error", "sampling.max_treedepth", "max_treedepth must be a positive integer when specified.", f"{path}.max_treedepth", config.id)
        if config.cores is not None and (type(config.cores) is not int or config.cores < 1):
            add("error", "sampling.cores", "cores must be a positive integer when specified.", f"{path}.cores", config.id)

    result_ids: set[str] = set()
    for result in project.result_manifests:
        path = f"result_manifests.{result.id}"
        check_id(result.id, path, result.id)
        if result.id in result_ids:
            add("error", "result.duplicate_id", f"Duplicate result manifest ID {result.id!r}.", path, result.id)
        result_ids.add(result.id)
        if not _SHA256_RE.fullmatch(result.model_fingerprint):
            add("error", "result.fingerprint_invalid", "Result model_fingerprint must be a 64-character lowercase SHA-256 digest.", f"{path}.model_fingerprint", result.id)
        if result.sampling_config_id not in sampling_config_by_id:
            add("error", "result.unknown_sampling_config", f"Unknown sampling configuration {result.sampling_config_id!r}.", path, result.id)
        if not result.variable_ids or len(set(result.variable_ids)) != len(result.variable_ids):
            add("error", "result.variable_ids", "Result manifest must contain a non-empty ordered list of unique variable IDs.", f"{path}.variable_ids", result.id)
        for variable_id in result.variable_ids:
            if variable_id not in variables:
                add("error", "result.unknown_variable", f"Unknown posterior variable {variable_id!r}.", path, result.id)
            elif _enum_value(variables[variable_id].status) != "latent":
                add("error", "result.nonlatent_variable", f"Posterior variable {variable_id!r} is not latent.", path, result.id)
        if len(set(result.observation_ids)) != len(result.observation_ids):
            add("error", "result.duplicate_observation", "Result manifest observation IDs must be unique.", f"{path}.observation_ids", result.id)
        for observation_id in result.observation_ids:
            if observation_id not in observations:
                add("error", "result.unknown_observation", f"Unknown posterior predictive observation {observation_id!r}.", path, result.id)
            elif _enum_value(observations[observation_id].status) != "observed":
                add("error", "result.nonobserved_observation", f"Predictive result references a non-observed row {observation_id!r}.", path, result.id)
        if result.status not in {"current", "stale"}:
            add("error", "result.status", "Result status must be 'current' or 'stale'.", f"{path}.status", result.id)
        if not result.artifacts:
            add("error", "result.artifacts_missing", "A result manifest must reference at least one result artifact.", f"{path}.artifacts", result.id)
        artifact_paths: set[str] = set()
        artifact_kinds: set[str] = set()
        for artifact in result.artifacts:
            artifact_path = artifact.path
            if not _nonempty(artifact_path):
                add("error", "result.artifact_path", "Result artifact path must not be empty.", path, result.id)
            if artifact.path in artifact_paths:
                add("error", "result.duplicate_artifact_path", f"Duplicate result artifact path {artifact_path!r}.", path, result.id)
            artifact_paths.add(artifact_path)
            if artifact.kind in artifact_kinds:
                add("error", "result.duplicate_artifact_kind", f"Duplicate result artifact kind {artifact.kind!r}.", path, result.id)
            artifact_kinds.add(artifact.kind)
            from pathlib import PurePosixPath
            safe_path = PurePosixPath(artifact_path)
            if safe_path.is_absolute() or not safe_path.parts or ".." in safe_path.parts or "\\" in artifact_path:
                add("error", "result.unsafe_path", f"Unsafe result artifact path {artifact_path!r}.", path, result.id)
            if not _SHA256_RE.fullmatch(artifact.sha256):
                add("error", "result.artifact_hash", f"Invalid SHA-256 for result artifact {artifact_path!r}.", path, result.id)
            if not _nonempty(artifact.kind):
                add("error", "result.artifact_kind", "Result artifact kind must not be empty.", path, result.id)

    resolved = project.resolved_parameters
    if resolved is None:
        if inference_ready:
            add("error", "parameters.unresolved", "Project has no resolved numerical model parameters.", "project.resolved_parameters", recommendation="Resolve profile rules into explicit prior and noise parameters before inference.")
        else:
            add("warning", "parameters.unresolved", "Prior and noise parameters have not yet been resolved.", "project.resolved_parameters")
    else:
        if resolved.model_fingerprint is not None:
            for result in project.result_manifests:
                if result.status == "current" and result.model_fingerprint != resolved.model_fingerprint:
                    add("error", "result.fingerprint_mismatch", "A result marked current does not match the resolved model fingerprint.", f"result_manifests.{result.id}", result.id, "Mark the result stale or restore the exact model snapshot.")
        if resolved.profile_id != project.profile_id or resolved.profile_version != project.profile_version:
            add("error", "parameters.profile_mismatch", "Resolved parameters do not match the project's profile ID and version.", "project.resolved_parameters")
        prior_by_variable: dict[str, object] = {}
        prior_ids: set[str] = set()
        for prior in resolved.priors:
            path = f"resolved_parameters.priors.{prior.id}"
            check_id(prior.id, path, prior.id)
            if prior.id in prior_ids:
                add("error", "prior.duplicate_id", f"Duplicate prior specification ID {prior.id!r}.", path, prior.id)
            prior_ids.add(prior.id)
            if prior.variable_id not in variables:
                add("error", "prior.unknown_variable", f"Prior references unknown variable {prior.variable_id!r}.", path, prior.id)
                continue
            if prior.variable_id in prior_by_variable:
                add("error", "prior.duplicate_variable", f"More than one resolved prior targets {prior.variable_id!r}.", path, prior.id)
            prior_by_variable[prior.variable_id] = prior
            variable = variables[prior.variable_id]
            if _enum_value(variable.status) != "latent":
                add("error", "prior.nonlatent_variable", "Resolved priors may only target latent variables.", path, prior.id)
            if not _finite_number(prior.location):
                add("error", "prior.location", "Prior location must be finite.", f"{path}.location", prior.id)
            if not _finite_number(prior.scale) or float(prior.scale) <= 0:
                add("error", "prior.scale", "Prior scale (standard deviation) must be finite and positive.", f"{path}.scale", prior.id)
            if prior.distribution not in {"normal", "truncated_normal", "lognormal"}:
                add("error", "prior.distribution", f"Unsupported prior distribution {prior.distribution!r}.", path, prior.id)
            if prior.distribution == "truncated_normal":
                if prior.lower_bound is None or not _finite_number(prior.lower_bound):
                    add("error", "prior.truncation_bound", "Truncated Normal prior requires a finite lower bound.", path, prior.id)
                elif variable.support.kind == SupportKind.NONNEGATIVE and float(prior.lower_bound) < 0:
                    add("error", "prior.support_mismatch", "Truncated Normal lower bound conflicts with the variable's non-negative support.", path, prior.id)
            if prior.distribution == "normal" and variable.support.kind in {SupportKind.NONNEGATIVE, SupportKind.POSITIVE}:
                add("error", "prior.support_mismatch", "A Normal prior does not respect this variable's non-negative support.", path, prior.id, "Use a support-compatible prior such as a lower-truncated Normal or Lognormal.")
            if prior.distribution == "lognormal" and variable.support.kind not in {SupportKind.POSITIVE, SupportKind.NONNEGATIVE}:
                add("error", "prior.support_mismatch", "Lognormal prior requires positive or non-negative variable support.", path, prior.id)
            for bound_name, bound_value in (("lower_bound", prior.lower_bound), ("upper_bound", prior.upper_bound)):
                if bound_value is not None and not _finite_number(bound_value):
                    add("error", "prior.bound", f"Prior {bound_name} must be finite when supplied.", f"{path}.{bound_name}", prior.id)
            if prior.lower_bound is not None and prior.upper_bound is not None and _finite_number(prior.lower_bound) and _finite_number(prior.upper_bound) and float(prior.lower_bound) >= float(prior.upper_bound):
                add("error", "prior.bounds", "Prior lower_bound must be smaller than upper_bound.", path, prior.id)
            if prior.source_variance is not None and (not _finite_number(prior.source_variance) or float(prior.source_variance) <= 0):
                add("error", "prior.source_variance", "Preserved source variance must be finite and positive.", f"{path}.source_variance", prior.id)
            elif prior.source_variance is not None and _finite_number(prior.scale) and abs(float(prior.source_variance) - float(prior.scale) ** 2) > max(1e-12, 1e-9 * abs(float(prior.source_variance))):
                add("error", "prior.scale_variance_mismatch", "Resolved SD squared does not match the preserved source variance.", path, prior.id, "Convert source variance to SD exactly once when resolving the prior.")
            for source_id in prior.source_record_ids:
                if source_id not in source_records:
                    add("error", "prior.unknown_source", f"Unknown prior source record {source_id!r}.", path, prior.id)

        latent_ids = {v.id for v in project.variables if _enum_value(v.status) == "latent"}
        missing_prior_ids = sorted(latent_ids - set(prior_by_variable))
        if missing_prior_ids:
            add(
                "error" if inference_ready else "warning",
                "prior.missing_latent",
                f"{len(missing_prior_ids)} latent variables have no resolved prior; first IDs: {', '.join(missing_prior_ids[:8])}.",
                "project.resolved_parameters.priors",
                recommendation="Resolve one prior per latent variable before inference.",
            )

        noise_by_id = {}
        for noise in resolved.noise_specifications:
            path = f"resolved_parameters.noise_specifications.{noise.id}"
            check_id(noise.id, path, noise.id)
            if noise.id in noise_by_id:
                add("error", "noise.duplicate_id", f"Duplicate noise specification ID {noise.id!r}.", path, noise.id)
            noise_by_id[noise.id] = noise
            if noise.target_kind not in {"observation", "constraint"}:
                add("error", "noise.target_kind", "Noise target_kind must be 'observation' or 'constraint'.", path, noise.id)
            if not noise.target_ids:
                add("error", "noise.no_targets", "Noise specification must target at least one observation or constraint.", path, noise.id)
            if len(set(noise.target_ids)) != len(noise.target_ids):
                add("error", "noise.duplicate_target", "Noise target IDs must be unique within one specification.", path, noise.id)
            if noise.scope not in {"per_observation", "shared", "per_group", "fixed"}:
                add("error", "noise.scope", f"Unsupported noise scope {noise.scope!r}.", path, noise.id)
            if noise.scope == "per_observation" and len(noise.target_ids) != 1:
                add("error", "noise.scope_targets", "Per-observation noise must target exactly one row.", path, noise.id)
            if noise.scope == "per_group" and not noise.group_id:
                add("error", "noise.group_missing", "Per-group noise requires a group_id.", path, noise.id)
            if noise.group_id is not None and noise.group_id not in groups:
                add("error", "noise.unknown_group", f"Unknown noise group {noise.group_id!r}.", path, noise.id)
            if noise.random_quantity != "standard_deviation":
                add("error", "noise.quantity", "Hierarchical noise must explicitly state whether it models standard deviation; Schema v2 currently requires standard_deviation.", path, noise.id)
            if _enum_value(noise.distribution) == "fixed":
                if not _finite_number(noise.fixed_sd) or float(noise.fixed_sd) <= 0:
                    add("error", "noise.fixed_sd", "Fixed noise requires a finite positive standard deviation.", path, noise.id)
                if noise.alpha is not None or noise.beta is not None:
                    add("error", "noise.fixed_hyperparameters", "Fixed noise must not also specify inverse-gamma hyperparameters.", path, noise.id)
            elif _enum_value(noise.distribution) == "inverse_gamma":
                if noise.scope == "fixed":
                    add("error", "noise.scope_distribution", "Inverse Gamma noise cannot use the fixed scope.", path, noise.id)
                if not _finite_number(noise.alpha) or float(noise.alpha) <= 0 or not _finite_number(noise.beta) or float(noise.beta) <= 0:
                    add("error", "noise.inverse_gamma_parameters", "Inverse Gamma noise requires positive finite alpha and beta parameters.", path, noise.id)
                if noise.fixed_sd is not None:
                    add("error", "noise.hierarchical_fixed_sd", "Hierarchical noise must not also specify fixed_sd.", path, noise.id)
            else:
                add("error", "noise.distribution", f"Unsupported noise distribution {_enum_value(noise.distribution)!r}.", path, noise.id)
            target_collection = observations if noise.target_kind == "observation" else constraints
            for target_id in noise.target_ids:
                if target_id not in target_collection:
                    add("error", "noise.unknown_target", f"Unknown {noise.target_kind} target {target_id!r}.", path, noise.id)

        for observation in project.observations:
            if observation.noise_specification_id:
                noise = noise_by_id.get(observation.noise_specification_id)
                if noise is None:
                    add("error", "observation.unknown_noise", f"Unknown noise specification {observation.noise_specification_id!r}.", f"observations.{observation.id}", observation.id)
                elif noise.target_kind != "observation" or observation.id not in noise.target_ids:
                    add("error", "observation.noise_target_mismatch", "Referenced noise specification does not target this observation.", f"observations.{observation.id}", observation.id)
        for constraint in project.constraints:
            if constraint.noise_specification_id:
                noise = noise_by_id.get(constraint.noise_specification_id)
                if noise is None:
                    add("error", "constraint.unknown_noise", f"Unknown noise specification {constraint.noise_specification_id!r}.", f"constraints.{constraint.id}", constraint.id)
                elif noise.target_kind != "constraint" or constraint.id not in noise.target_ids:
                    add("error", "constraint.noise_target_mismatch", "Referenced noise specification does not target this constraint.", f"constraints.{constraint.id}", constraint.id)

        if resolved.model_fingerprint is not None and not _SHA256_RE.fullmatch(resolved.model_fingerprint):
            add("error", "parameters.fingerprint_invalid", "Model fingerprint must be a 64-character lowercase SHA-256 digest.", "project.resolved_parameters.model_fingerprint")
        for source_name, digest in resolved.source_hashes.items():
            if not _SHA256_RE.fullmatch(str(digest)):
                add("error", "parameters.source_hash_invalid", f"Invalid SHA-256 for source {source_name!r}.", "project.resolved_parameters.source_hashes")

        if inference_ready:
            active_observations = [o for o in project.observations if o.status == ObservationStatus.OBSERVED]
            if not active_observations and not any(c.enabled for c in project.constraints):
                add("error", "inference.no_likelihood_rows", "At least one enabled observation or physical constraint is required.", "project")

    return ValidationReport(tuple(issues))


def validate_for_inference(project: Project, *, profile: ModelProfile | None = None) -> ValidationReport:
    """Strict validation gate before a future compiler or sampler is called."""
    return validate_project(project, profile=profile, inference_ready=True)
