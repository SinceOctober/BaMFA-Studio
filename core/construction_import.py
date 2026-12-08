"""Importer for the published Construction Aggregates England 2019 case.

The mapping follows the active setup/prior block in the supplied
``runaggregatemodel.ipynb`` and the original ``preprocessingagg.py``. The
separate ``prior.definepriors`` helper is imported by the notebook but its
call is commented out; it is not the prior construction used by this case.

This module builds a Schema v2 Project and deterministic model parameters.
It does not import PyMC, execute a sampler, or run posterior inference.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from hashlib import sha256
from math import isfinite, sqrt
from pathlib import Path
from typing import Any, Iterable

from .expressions import build_mass_balance_expression, linear_expression
from .profiles import get_profile
from .schema import (
    ConstraintKind,
    LinearExpression,
    LinearTerm,
    ModelKind,
    NoiseDistribution,
    NoiseSpecification,
    Observation,
    ObservationStatus,
    PhysicalConstraint,
    PriorDisposition,
    PriorEvidence,
    PriorSpecification,
    Process,
    ProcessGroup,
    Project,
    QuantityKind,
    RatioExpression,
    ResolvedModelParameters,
    SourceRecord,
    Support,
    SupportKind,
    Variable,
    VariableRole,
    VariableStatus,
)
from .validation import validate_for_inference


CONSTRUCTION_PROFILE_ID = "construction-aggregates-england-2019"
CONSTRUCTION_PROFILE_VERSION = "1.0.0"
CONSTRUCTION_SOURCE_COMMIT = "02688f1be181e06e7c29cda7b4e68aa7a4239456"

CONSTRUCTION_FILES = {
    "stock": "Aggregate_Stock_Simple_V8.txt",
    "flow": "Aggregate_Flow_Simple_V8.txt",
    "stock_prior": "Aggregate_Stock_Prior_Simple_V8.txt",
    "flow_prior": "Aggregate_Flow_Prior_Simple_V8.txt",
    "ratio": "Aggregate_Flow_Ratio.txt",
}
AUXILIARY_FILE = "Aggregate_Other_Flow_Simple_V8.txt"


class ConstructionImportError(ValueError):
    """Raised when the supplied Construction source tables are inconsistent."""


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return None if value.lower() in {"", "nan", "none", "null"} else value


def _read_table(path: Path, kind: str) -> tuple[list[SourceRecord], str]:
    payload = path.read_bytes()
    digest = sha256(payload).hexdigest()
    try:
        decoded = payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ConstructionImportError(f"{path.name}: expected UTF-8 text.") from exc

    lines: list[tuple[int, str]] = []
    for physical_line, raw in enumerate(decoded.splitlines(), start=1):
        line = raw.split("#", 1)[0]
        if line.strip():
            lines.append((physical_line, line))
    if not lines:
        raise ConstructionImportError(f"{path.name}: empty input table.")

    try:
        header = next(csv.reader([lines[0][1]]))
    except csv.Error as exc:
        raise ConstructionImportError(f"{path.name}: invalid CSV header.") from exc
    header = [str(item).strip() for item in header]
    if not header or any(not item for item in header) or len(set(header)) != len(header):
        raise ConstructionImportError(f"{path.name}: header names must be non-empty and unique.")

    records: list[SourceRecord] = []
    for physical_line, line in lines[1:]:
        try:
            cells = next(csv.reader([line]))
        except csv.Error as exc:
            raise ConstructionImportError(f"{path.name}:{physical_line}: invalid CSV row.") from exc
        if len(cells) != len(header):
            raise ConstructionImportError(
                f"{path.name}:{physical_line}: expected {len(header)} columns, found {len(cells)}."
            )
        raw_values = {name: _clean(value) for name, value in zip(header, cells, strict=True)}
        if not any(value is not None for value in raw_values.values()):
            continue
        record_id = f"{kind}:{len(records) + 1:03d}"
        records.append(
            SourceRecord(
                id=record_id,
                source_file=path.name,
                source_sha256=digest,
                physical_row=physical_line,
                source_identifier=f"{path.name}:{physical_line}",
                raw_values=raw_values,
            )
        )
    return records, digest


def _number(value: Any, *, field: str, record_id: str, allow_missing: bool = True) -> float | None:
    if value is None:
        if allow_missing:
            return None
        raise ConstructionImportError(f"{record_id}: {field} is required.")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ConstructionImportError(f"{record_id}: {field} must be numeric, got {value!r}.") from exc
    if not isfinite(result):
        raise ConstructionImportError(f"{record_id}: {field} must be finite.")
    return result


def _integer(value: Any, *, field: str, record_id: str) -> int:
    number = _number(value, field=field, record_id=record_id, allow_missing=False)
    assert number is not None
    if not number.is_integer() or number < 0:
        raise ConstructionImportError(f"{record_id}: {field} must be a non-negative integer.")
    return int(number)


def _flag(record: SourceRecord, field: str) -> bool:
    value = _integer(record.raw_values.get(field), field=field, record_id=record.id)
    if value not in (0, 1):
        raise ConstructionImportError(f"{record.id}: {field} must be 0 or 1.")
    return bool(value)


def _members(value: Any, *, field: str, record_id: str, process_ids: set[int]) -> tuple[int, ...]:
    if value is None:
        raise ConstructionImportError(f"{record_id}: {field} is required for a parent endpoint.")
    try:
        values = tuple(sorted({_integer(part, field=field, record_id=record_id) for part in str(value).split("-")}))
    except ConstructionImportError:
        raise
    if not values or any(item not in process_ids for item in values):
        raise ConstructionImportError(f"{record_id}: {field} contains an unknown child process.")
    return values


def import_construction(
    data_dir: str | Path,
    *,
    model_unit: str,
    scale: float = 1.0,
    noise_mode: str = "fixed",
    ratios_enabled: bool = True,
    include_auxiliary: bool = True,
) -> Project:
    """Import the published England 2019 Construction Aggregates case.

    Parameters
    ----------
    data_dir:
        Directory containing the five inference TXT files. The 13-row
        ``Aggregate_Other_Flow_Simple_V8.txt`` file is retained as auxiliary
        provenance only; the published main notebook does not read it.
    model_unit:
        Explicit computational mass unit, e.g. ``"kt"`` for the published
        scale=1.0 data. Units are labels; this importer does not convert them.
    scale:
        Reproduces the notebook's scalar conversion: source quantities are
        divided by ``scale``. The published reference uses 1.0.
    noise_mode:
        ``"fixed"`` reproduces the active notebook default. ``"hierarchical"``
        selects its optional InverseGamma observation-noise branch; balance
        noise remains fixed in both modes.
    ratios_enabled:
        Whether the 81 ratio observations enter the likelihood. Ratio
        expressions are retained even when the likelihood switch is off.
    include_auxiliary:
        Retain the unused 13-row auxiliary flow table as SourceRecords if it
        exists. It never creates variables, observations or constraints.
    """
    root = Path(data_dir)
    if not isinstance(model_unit, str) or not model_unit.strip():
        raise ConstructionImportError("Specify an explicit computational mass unit, such as 'kt'.")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not isfinite(float(scale)) or float(scale) <= 0:
        raise ConstructionImportError("scale must be a finite positive number.")
    scale = float(scale)
    if noise_mode not in {"fixed", "hierarchical"}:
        raise ConstructionImportError("noise_mode must be 'fixed' or 'hierarchical'.")

    tables: dict[str, list[SourceRecord]] = {}
    source_hashes: dict[str, str] = {}
    for kind, filename in CONSTRUCTION_FILES.items():
        records, digest = _read_table(root / filename, kind)
        tables[kind] = records
        source_hashes[filename] = digest
    if include_auxiliary and (root / AUXILIARY_FILE).exists():
        auxiliary, digest = _read_table(root / AUXILIARY_FILE, "auxiliary_flow")
        tables["auxiliary"] = auxiliary
        source_hashes[AUXILIARY_FILE] = digest
    else:
        tables["auxiliary"] = []

    stock = tables["stock"]
    flow = tables["flow"]
    stock_prior = tables["stock_prior"]
    flow_prior = tables["flow_prior"]
    ratio = tables["ratio"]
    profile = get_profile(CONSTRUCTION_PROFILE_ID)

    # The published case is one England accounting period. Do not silently
    # merge different years or locations into this archived profile.
    for kind in ("stock", "flow", "stock_prior", "flow_prior"):
        for record in tables[kind]:
            if str(record.raw_values.get("time")) != "2019" or record.raw_values.get("location") != "England":
                raise ConstructionImportError(
                    f"{record.id}: this profile accepts only England, 2019 records; use a separate adapter for other scopes."
                )

    # Atomic processes are the child rows of the stock table, ordered by their
    # original process number. The source numbering is provenance, not identity.
    atomic: dict[int, Process] = {}
    mass_conserved_indices: list[int] = []
    stock_child_order: dict[int, int] = {}
    for record in stock:
        if _flag(record, "ParentProcess"):
            continue
        index = _integer(record.raw_values.get("Processnumber"), field="Processnumber", record_id=record.id)
        if index in atomic:
            raise ConstructionImportError(f"{record.id}: duplicate child process number {index}.")
        process_name = record.raw_values.get("Process")
        if not process_name:
            raise ConstructionImportError(f"{record.id}: child process name is missing.")
        conserved = _integer(record.raw_values.get("massconserved"), field="massconserved", record_id=record.id)
        if conserved not in (0, 1):
            raise ConstructionImportError(f"{record.id}: massconserved must be 0 or 1.")
        atomic[index] = Process(
            id=f"P{index:03d}",
            name=str(process_name),
            source_number=index,
            metadata={"mass_conserved": bool(conserved), "source_record_id": record.id},
        )
        if conserved == 1:
            mass_conserved_indices.append(index)
        stock_child_order[index] = len(stock_child_order)
    m = len(atomic)
    if not m or set(atomic) != set(range(m)):
        raise ConstructionImportError("Child process numbers must be consecutive from zero.")
    process_number_set = set(atomic)
    n_legacy = m + m * m

    def flow_indices(sources: tuple[int, ...], targets: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(m + source * m + target for source in sources for target in targets)

    # ProcessGroup registry: key on both source label and membership. This
    # preserves the two misspelled flow-source labels in the original tables
    # rather than silently merging them with similarly named stock groups.
    group_ids: dict[tuple[str, tuple[int, ...]], str] = {}
    group_sources: dict[tuple[str, tuple[int, ...]], list[str]] = defaultdict(list)
    group_alias_records: dict[tuple[str, tuple[int, ...]], list[dict[str, Any]]] = defaultdict(list)

    def register_group(label: Any, members: tuple[int, ...], record: SourceRecord, endpoint: str) -> None:
        key = (str(label), members)
        if key not in group_ids:
            group_ids[key] = f"G{len(group_ids):03d}"
        group_sources[key].append(record.id)
        group_alias_records[key].append({"source_record_id": record.id, "endpoint": endpoint, "source_label": str(label)})

    def stock_row(record: SourceRecord) -> tuple[tuple[int, ...], int]:
        parent = _flag(record, "ParentProcess")
        index = _integer(record.raw_values.get("Processnumber"), field="Processnumber", record_id=record.id)
        if parent:
            members = _members(record.raw_values.get("Subprocessnumbers"), field="Subprocessnumbers", record_id=record.id, process_ids=process_number_set)
            register_group(record.raw_values.get("Process"), members, record, "stock")
            return members, 1
        if index not in process_number_set:
            raise ConstructionImportError(f"{record.id}: unknown child stock process {index}.")
        return (index,), 0

    def flow_row(record: SourceRecord) -> tuple[tuple[int, ...], int]:
        from_parent = _flag(record, "ParentProcessFlowfrom")
        to_parent = _flag(record, "ParentProcessFlowto")
        source_index = _integer(record.raw_values.get("Flownumberfrom"), field="Flownumberfrom", record_id=record.id)
        target_index = _integer(record.raw_values.get("Flownumberto"), field="Flownumberto", record_id=record.id)
        if from_parent:
            sources = _members(record.raw_values.get("Subprocessnumbersfrom"), field="Subprocessnumbersfrom", record_id=record.id, process_ids=process_number_set)
            register_group(record.raw_values.get("From"), sources, record, "flow_from")
        else:
            if source_index not in process_number_set:
                raise ConstructionImportError(f"{record.id}: unknown child source process {source_index}.")
            sources = (source_index,)
        if to_parent:
            targets = _members(record.raw_values.get("Subprocessnumbersto"), field="Subprocessnumbersto", record_id=record.id, process_ids=process_number_set)
            register_group(record.raw_values.get("to"), targets, record, "flow_to")
        else:
            if target_index not in process_number_set:
                raise ConstructionImportError(f"{record.id}: unknown child target process {target_index}.")
            targets = (target_index,)
        aggregate_code = (1 if to_parent else 0) + (2 if from_parent else 0)
        return flow_indices(sources, targets), aggregate_code

    # Row order follows the published preprocessing function: direct child
    # stock/flow rows, parent stock rows, child-to-parent, parent-to-child,
    # then parent-to-parent flow rows.
    row_specs: list[dict[str, Any]] = []
    candidates: set[int] = set()
    structural_zero_indices: set[int] = set()
    variable_references: dict[int, set[str]] = defaultdict(set)
    direct_indices: set[int] = set()
    direct_flow_first_seen: dict[int, int] = {}

    for record in stock:
        indices, aggregate_code = stock_row(record)
        quantity = _number(record.raw_values.get("quantity"), field="quantity", record_id=record.id)
        if aggregate_code == 0:
            if indices[0] in direct_indices:
                raise ConstructionImportError(f"{record.id}: duplicate direct stock observation for legacy index {indices[0]}.")
            direct_indices.add(indices[0])
            order = (0, stock_child_order[indices[0]])
        else:
            order = (2, stock.index(record))
        candidates.update(indices)
        for index in indices:
            variable_references[index].add(record.id)
        if quantity == 0:
            structural_zero_indices.update(indices)
        row_specs.append({"record": record, "kind": "stock", "indices": indices, "aggregate_code": aggregate_code, "quantity": quantity, "order": order})

    # Direct flow order is the first-occurrence order of the child-to-child
    # Flownumber values in the published input table.
    direct_flow_records: list[tuple[SourceRecord, tuple[int, ...], int, float | None]] = []
    parent_flow_records: list[tuple[SourceRecord, tuple[int, ...], int, float | None]] = []
    for record in flow:
        indices, aggregate_code = flow_row(record)
        quantity = _number(record.raw_values.get("quantity"), field="quantity", record_id=record.id)
        if quantity is not None and quantity < 0:
            raise ConstructionImportError(f"{record.id}: a material flow cannot be negative.")
        if aggregate_code == 0:
            if indices[0] in direct_indices:
                raise ConstructionImportError(f"{record.id}: duplicate direct flow observation for legacy index {indices[0]}.")
            direct_indices.add(indices[0])
            direct_flow_first_seen[indices[0]] = len(direct_flow_first_seen)
            direct_flow_records.append((record, indices, aggregate_code, quantity))
        else:
            parent_flow_records.append((record, indices, aggregate_code, quantity))
        candidates.update(indices)
        for index in indices:
            variable_references[index].add(record.id)
        if quantity == 0:
            structural_zero_indices.update(indices)

    for record, indices, aggregate_code, quantity in direct_flow_records:
        row_specs.append({"record": record, "kind": "flow", "indices": indices, "aggregate_code": aggregate_code, "quantity": quantity, "order": (1, direct_flow_first_seen[indices[0]])})
    for record, indices, aggregate_code, quantity in parent_flow_records:
        # aggregate_code 1 = child-to-parent; 2 = parent-to-child; 3 = parent-to-parent
        row_specs.append({"record": record, "kind": "flow", "indices": indices, "aggregate_code": aggregate_code, "quantity": quantity, "order": (2 + aggregate_code, flow.index(record))})

    # Parent prior and ratio memberships also define named process groups.
    prior_specs: list[dict[str, Any]] = []
    for kind, records in (("stock_prior", stock_prior), ("flow_prior", flow_prior)):
        for record in records:
            if kind == "stock_prior":
                indices, aggregate_code = stock_row(record)
            else:
                indices, aggregate_code = flow_row(record)
            quantity = _number(record.raw_values.get("quantity"), field="quantity", record_id=record.id)
            if kind == "flow_prior" and quantity is not None and quantity < 0:
                raise ConstructionImportError(f"{record.id}: a flow prior cannot be negative.")
            for index in indices:
                variable_references[index].add(record.id)
            prior_specs.append({"record": record, "kind": kind, "indices": indices, "aggregate_code": aggregate_code, "quantity": quantity})

    ratio_specs: list[dict[str, Any]] = []
    for record in ratio:
        d = record.raw_values
        top_sources = _members(d.get("Processnumbersfromtop"), field="Processnumbersfromtop", record_id=record.id, process_ids=process_number_set)
        top_targets = _members(d.get("Processnumberstotop"), field="Processnumberstotop", record_id=record.id, process_ids=process_number_set)
        bottom_sources = _members(d.get("Processnumbersfrombottom"), field="Processnumbersfrombottom", record_id=record.id, process_ids=process_number_set)
        bottom_targets = _members(d.get("Processnumberstobottom"), field="Processnumberstobottom", record_id=record.id, process_ids=process_number_set)
        for label, members, endpoint in (
            (d.get("From_top"), top_sources, "ratio_top_from"),
            (d.get("To_top"), top_targets, "ratio_top_to"),
            (d.get("From_bottom"), bottom_sources, "ratio_bottom_from"),
            (d.get("To_bottom"), bottom_targets, "ratio_bottom_to"),
        ):
            if len(members) > 1:
                register_group(label, members, record, endpoint)
        top_indices = flow_indices(top_sources, top_targets)
        bottom_indices = flow_indices(bottom_sources, bottom_targets)
        value = _number(d.get("ratio"), field="ratio", record_id=record.id, allow_missing=False)
        assert value is not None
        if value < 0:
            raise ConstructionImportError(f"{record.id}: ratio observations must be non-negative.")
        candidates.update(top_indices)
        candidates.update(bottom_indices)
        for index in (*top_indices, *bottom_indices):
            variable_references[index].add(record.id)
        ratio_specs.append({"record": record, "top_indices": top_indices, "bottom_indices": bottom_indices, "value": value})

    if not candidates:
        raise ConstructionImportError("No child stock or flow variables were referenced by the source tables.")
    if any(index < 0 or index >= n_legacy for index in candidates):
        raise ConstructionImportError("A source row generated a legacy variable index outside the 49-process matrix.")
    active_indices = sorted(candidates - structural_zero_indices)
    zero_indices = sorted(candidates & structural_zero_indices)
    if not active_indices:
        raise ConstructionImportError("All candidate variables are structural zeros; no latent variables remain.")

    def variable_id(index: int) -> str:
        if index < m:
            return f"S{index:03d}"
        flow_index = index - m
        return f"F{flow_index // m:03d}_{flow_index % m:03d}"

    variables: list[Variable] = []
    for index in sorted(candidates):
        status = VariableStatus.STRUCTURAL_ZERO if index in structural_zero_indices else VariableStatus.LATENT
        shared = {
            "id": variable_id(index),
            "unit": model_unit,
            "status": status,
            "fixed_value": 0.0 if status == VariableStatus.STRUCTURAL_ZERO else None,
            "source_references": tuple(sorted(variable_references[index])),
            "metadata": {"legacy_index": index, "legacy_matrix_dimension": n_legacy},
        }
        if index < m:
            variables.append(
                Variable(
                    quantity_kind=QuantityKind.MASS,
                    role=VariableRole.STOCK_CHANGE,
                    support=Support(SupportKind.REAL),
                    process_id=atomic[index].id,
                    **shared,
                )
            )
        else:
            source_index, target_index = divmod(index - m, m)
            variables.append(
                Variable(
                    quantity_kind=QuantityKind.MASS,
                    role=VariableRole.FLOW,
                    support=Support(SupportKind.NONNEGATIVE, lower_bound=0.0),
                    source_process_id=atomic[source_index].id,
                    target_process_id=atomic[target_index].id,
                    **shared,
                )
            )

    # Materialise ProcessGroups after all source references have been collected.
    process_groups = tuple(
        ProcessGroup(
            id=group_id,
            name=key[0],
            member_process_ids=tuple(atomic[index].id for index in key[1]),
            source_references=tuple(dict.fromkeys(group_sources[key])),
            metadata={
                "legacy_member_numbers": list(key[1]),
                "source_labels": list(dict.fromkeys(item["source_label"] for item in group_alias_records[key])),
                "source_endpoints": group_alias_records[key],
            },
        )
        for key, group_id in group_ids.items()
    )

    linear_expressions: list[LinearExpression] = []
    observations: list[Observation] = []
    constraints: list[PhysicalConstraint] = []
    noise_specs: list[NoiseSpecification] = []
    expression_by_id: dict[str, LinearExpression] = {}

    def add_expression(expression: LinearExpression) -> None:
        if expression.id in expression_by_id:
            raise ConstructionImportError(f"Duplicate expression ID {expression.id!r}.")
        expression_by_id[expression.id] = expression
        linear_expressions.append(expression)

    def make_expression(expression_id: str, indices: Iterable[int], *, label: str | None, source_id: str) -> LinearExpression:
        terms = tuple(LinearTerm(variable_id(index), 1.0) for index in sorted(set(indices)))
        if not terms:
            raise ConstructionImportError(f"{source_id}: expression {expression_id!r} has no referenced child variables.")
        return linear_expression(
            expression_id,
            terms,
            unit=model_unit,
            label=label,
            source_references=(source_id,),
        )

    # Parent/child aggregate expressions retain structural-zero terms. The
    # compiler converts them to fixed zero offsets, matching legacy compaction.
    for row in sorted(row_specs, key=lambda item: item["order"]):
        record = row["record"]
        kind = row["kind"]
        indices = row["indices"]
        expression_id = f"expr:{record.id}"
        if kind == "stock":
            label = str(record.raw_values.get("Process"))
            likelihood = "normal"
        else:
            label = f"{record.raw_values.get('From')} → {record.raw_values.get('to')}"
            likelihood = "truncated_normal"
        expression = make_expression(expression_id, indices, label=label, source_id=record.id)
        add_expression(expression)

        quantity = row["quantity"]
        status = (
            ObservationStatus.MISSING if quantity is None
            else ObservationStatus.DISABLED if quantity == 0
            else ObservationStatus.OBSERVED
        )
        observation_id = record.id
        noise_id = None
        if status == ObservationStatus.OBSERVED:
            nominal_sd = max(abs(quantity / scale) / 10.0, 0.3)
            noise_id = f"noise:{observation_id}"
            if noise_mode == "fixed":
                noise_specs.append(
                    NoiseSpecification(
                        id=noise_id,
                        target_ids=(observation_id,),
                        target_kind="observation",
                        distribution=NoiseDistribution.FIXED,
                        scope="fixed",
                        fixed_sd=nominal_sd,
                    )
                )
            else:
                noise_specs.append(
                    NoiseSpecification(
                        id=noise_id,
                        target_ids=(observation_id,),
                        target_kind="observation",
                        distribution=NoiseDistribution.INVERSE_GAMMA,
                        scope="per_observation",
                        alpha=4.0,
                        beta=3.0 * nominal_sd,
                    )
                )
        observations.append(
            Observation(
                id=observation_id,
                expression_id=expression_id,
                value=None if quantity is None else quantity / scale,
                unit=model_unit,
                status=status,
                likelihood_distribution=likelihood,
                noise_specification_id=noise_id,
                source_record_id=record.id,
                label=label,
                metadata={
                    "legacy_kind": kind,
                    "legacy_aggregate_code": row["aggregate_code"],
                    "legacy_indices": list(indices),
                    "legacy_row_order": list(row["order"]),
                    "source_quantity": quantity,
                    "scale": scale,
                },
            )
        )

    ratio_expressions: list[RatioExpression] = []
    for spec in ratio_specs:
        record = spec["record"]
        numerator_id = f"ratio_num:{record.id}"
        denominator_id = f"ratio_den:{record.id}"
        numerator = make_expression(
            numerator_id,
            spec["top_indices"],
            label=f"{record.raw_values.get('From_top')} → {record.raw_values.get('To_top')}",
            source_id=record.id,
        )
        denominator = make_expression(
            denominator_id,
            spec["bottom_indices"],
            label=f"{record.raw_values.get('From_bottom')} → {record.raw_values.get('To_bottom')}",
            source_id=record.id,
        )
        add_expression(numerator)
        add_expression(denominator)
        ratio_id = f"ratio_expr:{record.id}"
        ratio_expressions.append(
            RatioExpression(
                id=ratio_id,
                numerator_expression_id=numerator_id,
                denominator_expression_id=denominator_id,
                label=f"{numerator.label} / {denominator.label}",
                source_references=(record.id,),
            )
        )
        value = spec["value"]
        status = ObservationStatus.OBSERVED if ratios_enabled else ObservationStatus.DISABLED
        noise_id = None
        if ratios_enabled:
            nominal_sd = max(0.3 * value, 0.01)
            noise_id = f"noise:{record.id}"
            if noise_mode == "fixed":
                noise_specs.append(
                    NoiseSpecification(
                        id=noise_id,
                        target_ids=(record.id,),
                        target_kind="observation",
                        distribution=NoiseDistribution.FIXED,
                        scope="fixed",
                        fixed_sd=nominal_sd,
                    )
                )
            else:
                noise_specs.append(
                    NoiseSpecification(
                        id=noise_id,
                        target_ids=(record.id,),
                        target_kind="observation",
                        distribution=NoiseDistribution.INVERSE_GAMMA,
                        scope="per_observation",
                        alpha=4.0,
                        beta=3.0 * nominal_sd,
                    )
                )
        observations.append(
            Observation(
                id=record.id,
                expression_id=ratio_id,
                value=value,
                unit="1",
                status=status,
                likelihood_distribution="normal",
                noise_specification_id=noise_id,
                source_record_id=record.id,
                label=ratio_expressions[-1].label,
                metadata={
                    "legacy_ratio_index": len(ratio_expressions) - 1,
                    "numerator_legacy_indices": list(spec["top_indices"]),
                    "denominator_legacy_indices": list(spec["bottom_indices"]),
                    "ratio_likelihood_enabled": ratios_enabled,
                },
            )
        )

    # Build exactly the 40 selected process balances (child process numbers 2–41).
    balance_noise_id = "noise:mass-balance"
    balance_ids = tuple(f"constraint:{index:03d}" for index in mass_conserved_indices)
    balance_sd = 300.0 / scale
    noise_specs.append(
        NoiseSpecification(
            id=balance_noise_id,
            target_ids=balance_ids,
            target_kind="constraint",
            distribution=NoiseDistribution.FIXED,
            scope="fixed",
            fixed_sd=balance_sd,
        )
    )
    for balance_order, process_index in enumerate(mass_conserved_indices):
        process = atomic[process_index]
        expression = build_mass_balance_expression(
            process.id,
            variables,
            expression_id=f"balance:{process_index:03d}",
            unit=model_unit,
        )
        add_expression(expression)
        constraints.append(
            PhysicalConstraint(
                id=f"constraint:{process_index:03d}",
                expression_id=expression.id,
                target=0.0,
                unit=model_unit,
                kind=ConstraintKind.MASS_BALANCE,
                enabled=True,
                likelihood_distribution="normal",
                noise_specification_id=balance_noise_id,
                process_id=process.id,
                label=f"{process.name} mass balance",
                metadata={"legacy_process_index": process_index, "legacy_balance_order": balance_order},
            )
        )

    # Reproduce the active notebook's prior construction. The prior.py helper
    # is not called by the published main notebook.
    prior_location: dict[int, float] = {index: 1000.0 / scale for index in active_indices}
    prior_variance: dict[int, float] = {index: 10000000.0 / scale**2 for index in active_indices}
    final_prior_source: dict[int, str | None] = {index: None for index in active_indices}
    final_prior_rule: dict[int, str] = {index: "construction_base_default" for index in active_indices}

    def assign_prior(record: SourceRecord, indices: Iterable[int], *, kind: str, aggregate_code: int, quantity: float | None) -> None:
        if quantity is None:
            raise ConstructionImportError(f"{record.id}: active Construction prior rows require a numeric quantity.")
        targets = tuple(sorted(set(indices)))
        for index in targets:
            if index not in active_indices:
                continue
            if kind == "stock_prior" and aggregate_code == 0:
                location = quantity / scale
                variance = 4.0 * location**2
                rule_id = "construction_child_stock_override"
            elif kind == "flow_prior" and aggregate_code == 0:
                if quantity == 0:
                    location = quantity / scale + 0.1
                    variance = 0.01
                else:
                    location = quantity / scale
                    variance = 4.0 * location**2
                rule_id = "construction_child_flow_override"
            else:
                if kind == "stock_prior":
                    member_count = len(targets)
                    location = max(quantity / (scale * member_count), 100.0 / scale)
                elif aggregate_code == 1:  # child-to-parent
                    member_count = len(targets)
                    location = max(quantity / (scale * member_count), 100.0 / scale)
                elif aggregate_code == 2:  # parent-to-child
                    member_count = len(targets)
                    location = max(quantity / (scale * member_count), 100.0 / scale)
                elif aggregate_code == 3:  # parent-to-parent Cartesian allocation
                    member_count = len(targets)
                    location = max(quantity / (scale * member_count), 0.0 / scale)
                else:
                    raise ConstructionImportError(f"{record.id}: unsupported aggregate prior rule.")
                variance = 10.0 * location**2
                rule_id = "construction_parent_prior_allocation"
            if not isfinite(location) or not isfinite(variance) or variance <= 0:
                raise ConstructionImportError(
                    f"{record.id}: notebook prior resolution produced an invalid location/variance for legacy index {index}."
                )
            prior_location[index] = location
            prior_variance[index] = variance
            final_prior_source[index] = record.id
            final_prior_rule[index] = rule_id

    # The notebook applies parent stock, child-to-parent, parent-to-child,
    # parent-to-parent, then child stock and child flow rows. Later assignments
    # overwrite earlier assignments on the same child variable.
    for record in stock_prior:
        indices, aggregate_code = stock_row(record)
        quantity = _number(record.raw_values.get("quantity"), field="quantity", record_id=record.id)
        if aggregate_code != 0:
            assign_prior(record, indices, kind="stock_prior", aggregate_code=aggregate_code, quantity=quantity)
    for aggregate_code in (1, 2, 3):
        for record in flow_prior:
            indices, row_code = flow_row(record)
            if row_code != aggregate_code:
                continue
            quantity = _number(record.raw_values.get("quantity"), field="quantity", record_id=record.id)
            assign_prior(record, indices, kind="flow_prior", aggregate_code=row_code, quantity=quantity)
    for record in stock_prior:
        indices, aggregate_code = stock_row(record)
        if aggregate_code != 0:
            continue
        quantity = _number(record.raw_values.get("quantity"), field="quantity", record_id=record.id)
        assign_prior(record, indices, kind="stock_prior", aggregate_code=aggregate_code, quantity=quantity)
    for record in flow_prior:
        indices, aggregate_code = flow_row(record)
        if aggregate_code != 0:
            continue
        quantity = _number(record.raw_values.get("quantity"), field="quantity", record_id=record.id)
        assign_prior(record, indices, kind="flow_prior", aggregate_code=aggregate_code, quantity=quantity)

    # Prior evidence preserves all input rows and explicitly records which
    # allocations survived later child-level overrides.
    prior_evidence: list[PriorEvidence] = []
    for record in (*stock_prior, *flow_prior):
        spec = next(item for item in prior_specs if item["record"].id == record.id)
        indices = spec["indices"]
        aggregate_code = spec["aggregate_code"]
        is_aggregate = aggregate_code != 0
        target_expression_id: str | None = None
        target_variable_id: str | None = None
        if is_aggregate:
            target_expression_id = f"prior_expr:{record.id}"
            expression = make_expression(target_expression_id, indices, label=f"Prior allocation: {record.id}", source_id=record.id)
            add_expression(expression)
            active_targets = [index for index in indices if index in active_indices]
            retained_targets = [index for index in active_targets if final_prior_source[index] == record.id]
            disposition = (
                PriorDisposition.INACTIVE if not active_targets
                else PriorDisposition.USED if retained_targets
                else PriorDisposition.OVERRIDDEN
            )
        else:
            index = indices[0]
            target_variable_id = variable_id(index)
            if index not in active_indices:
                disposition = PriorDisposition.INACTIVE
            elif final_prior_source[index] == record.id:
                disposition = PriorDisposition.USED
            else:
                disposition = PriorDisposition.OVERRIDDEN
            active_targets = [index] if index in active_indices else []
            retained_targets = [index] if index in active_indices and final_prior_source[index] == record.id else []
        quantity = _number(record.raw_values.get("quantity"), field="quantity", record_id=record.id)
        prior_evidence.append(
            PriorEvidence(
                id=f"evidence:{record.id}",
                source_record_id=record.id,
                disposition=disposition,
                target_variable_id=target_variable_id,
                target_expression_id=target_expression_id,
                quantity=None if quantity is None else quantity / scale,
                metadata={
                    "legacy_kind": spec["kind"],
                    "legacy_aggregate_code": aggregate_code,
                    "allocated_legacy_indices": list(indices),
                    "active_legacy_indices": active_targets,
                    "retained_legacy_indices": retained_targets,
                    "overridden_legacy_indices": [index for index in active_targets if index not in retained_targets],
                    "scale": scale,
                },
            )
        )

    priors: list[PriorSpecification] = []
    for index in active_indices:
        location = prior_location[index]
        variance = prior_variance[index]
        if not isfinite(location) or not isfinite(variance) or variance <= 0:
            raise ConstructionImportError(f"Invalid resolved prior for legacy variable {index}.")
        is_stock = index < m
        source_record_id = final_prior_source[index]
        rule_id = final_prior_rule[index]
        priors.append(
            PriorSpecification(
                id=f"prior:{variable_id(index)}",
                variable_id=variable_id(index),
                distribution="normal" if is_stock else "truncated_normal",
                location=location,
                scale=sqrt(variance),
                lower_bound=None if is_stock else 0.0,
                source="notebook_default" if source_record_id is None else ("aggregate_prior" if rule_id == "construction_parent_prior_allocation" else "child_prior"),
                source_record_ids=() if source_record_id is None else (source_record_id,),
                profile_id=profile.id,
                profile_version=profile.version,
                rule_id=rule_id,
                source_variance=variance,
                metadata={"legacy_index": index, "scale": scale, "notebook_variance": variance},
            )
        )

    resolved = ResolvedModelParameters(
        profile_id=profile.id,
        profile_version=profile.version,
        priors=tuple(priors),
        noise_specifications=tuple(noise_specs),
        compiler_version="d07-construction-import-v1",
        source_hashes=source_hashes,
        metadata={
            "noise_mode": noise_mode,
            "ratios_enabled": ratios_enabled,
            "scale": scale,
            "prior_construction": "active runaggregatemodel.ipynb cell 1",
            "prior_helper_call": "commented_out",
        },
    )

    source_records = tuple(record for kind in ("stock", "flow", "stock_prior", "flow_prior", "ratio", "auxiliary") for record in tables[kind])
    active_legacy_index_map = {variable_id(index): index for index in active_indices}
    project = Project(
        project_id="construction-aggregates-england-2019",
        name="Construction Aggregates — England 2019",
        model_kind=ModelKind.BAMFA,
        unit_system=model_unit,
        period="2019",
        processes=tuple(atomic[index] for index in range(m)),
        variables=tuple(variables),
        process_groups=process_groups,
        linear_expressions=tuple(linear_expressions),
        ratio_expressions=tuple(ratio_expressions),
        observations=tuple(observations),
        constraints=tuple(constraints),
        source_records=source_records,
        prior_evidence=tuple(prior_evidence),
        resolved_parameters=resolved,
        profile_id=profile.id,
        profile_version=profile.version,
        location="England",
        materials=("construction aggregates",),
        metadata={
            "case_study": "Construction Aggregates England 2019",
            "source_archive_commit": CONSTRUCTION_SOURCE_COMMIT,
            "source_hashes": source_hashes,
            "scale": scale,
            "legacy_process_count": m,
            "legacy_matrix_dimension": n_legacy,
            "active_legacy_indices": active_indices,
            "structural_zero_legacy_indices": zero_indices,
            "active_legacy_index_map": active_legacy_index_map,
            "mass_conserved_process_indices": mass_conserved_indices,
            "ratio_likelihood_enabled": ratios_enabled,
            "noise_mode": noise_mode,
            "auxiliary_table_used_for_inference": False,
            "prior_construction": "active runaggregatemodel.ipynb cell 1; prior.definepriors call is commented out",
            "unused_prior_helper": "prior.py definepriors is not the active notebook prior construction",
            "reference_notebook_sha256": "0fc3f5967cd5acba5fffab8e2ec4a13dfdd8d075a621272ebb31700f13fcff69",
        },
    )
    validate_for_inference(project, profile=profile).raise_for_errors()
    return project


def main(argv: list[str] | None = None) -> int:
    """Run a deterministic importer/compiler check from the command line."""
    import argparse
    from .compiler import compile_model

    parser = argparse.ArgumentParser(description="Import and compile Construction Aggregates England 2019 without MCMC.")
    parser.add_argument("--data-dir", required=True, help="Directory containing the Construction TXT input tables.")
    parser.add_argument("--unit", required=True, help="Explicit computational mass unit, e.g. kt.")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--noise-mode", choices=("fixed", "hierarchical"), default="fixed")
    parser.add_argument("--ratios", choices=("on", "off"), default="on")
    args = parser.parse_args(argv)
    project = import_construction(
        args.data_dir, model_unit=args.unit, scale=args.scale,
        noise_mode=args.noise_mode, ratios_enabled=(args.ratios == "on"),
    )
    compiled = compile_model(project)
    print("Construction Aggregates — England 2019")
    print(f"Processes: {len(project.processes)}")
    print(f"Process groups: {len(project.process_groups)}")
    print(f"Variables: {len(project.variables)} ({len(compiled.variable_ids)} latent)")
    print(f"Structural zeros: {sum(v.status == VariableStatus.STRUCTURAL_ZERO for v in project.variables)}")
    print(f"Observed linear rows: {sum(row.kind == 'observation' for row in compiled.linear_rows)}")
    print(f"Mass-balance constraints: {len(project.constraints)}")
    print(f"Ratio observations: {len(compiled.ratio_rows)} enabled")
    print(f"Prior specifications: {len(project.resolved_parameters.priors)}")
    print("Deterministic import and compilation: PASS")
    return 0


if __name__ == "__main__":  # pragma: no cover - command-line entry point
    raise SystemExit(main())


__all__ = [
    "AUXILIARY_FILE",
    "CONSTRUCTION_FILES",
    "CONSTRUCTION_PROFILE_ID",
    "CONSTRUCTION_PROFILE_VERSION",
    "CONSTRUCTION_SOURCE_COMMIT",
    "ConstructionImportError",
    "import_construction",
]
