"""Transactional edits of existing resolved BaMFA parameters; no sampling."""
import csv
import io
import math
from dataclasses import replace

from . import schema as s
from .fingerprint import model_fingerprint, refresh_result_status
from .validation import validate_project, validate_for_inference
from .compiler import compile_model

COLUMNS = {
    'priors': ('id', 'distribution', 'source_process', 'target_process', 'stock_process', 'location', 'sd'),
    'observations': ('id', 'expression', 'likelihood', 'noise_id', 'status', 'value'),
    'noise': ('id', 'targets', 'sd'),
}
EDITABLE = {'priors': ('location', 'sd'), 'observations': ('status', 'value'), 'noise': ('sd',)}
MAX_CSV_BYTES = 2_000_000


def table_rows(project, table):
    """Existing Normal/Truncated Normal priors, observations and fixed observation SDs.

    IDs are stable, not presentation aliases. No topology or distribution edits.
    A shared noise specification appears only once.
    """
    if project.model_kind != s.ModelKind.BAMFA or table not in COLUMNS:
        raise ValueError('Unsupported batch table or model kind.')
    resolved = project.resolved_parameters
    if table == 'observations':
        return [dict(id=o.id, expression=o.expression_id, likelihood=o.likelihood_distribution,
                     noise_id=o.noise_specification_id or '', status=o.status.value, value=o.value)
                for o in project.observations]
    if resolved is None:
        return []
    if table == 'noise':
        return [dict(id=n.id, targets='; '.join(n.target_ids), sd=n.fixed_sd)
                for n in resolved.noise_specifications
                if n.target_kind == 'observation' and n.distribution == s.NoiseDistribution.FIXED]
    variables = {v.id: v for v in project.variables}
    return [dict(id=p.variable_id, distribution=p.distribution,
                 source_process=variables[p.variable_id].source_process_id or '',
                 target_process=variables[p.variable_id].target_process_id or '',
                 stock_process=variables[p.variable_id].process_id or '',
                 location=p.location, sd=p.scale)
            for p in resolved.priors if p.distribution in ('normal', 'truncated_normal')]


def _number(value, label, *, positive=False, optional=False):
    if value is None or (isinstance(value, str) and not value.strip()):
        if optional:
            return None
        raise ValueError(f'{label}: numeric value required.')
    if isinstance(value, bool):
        raise ValueError(f'{label}: numeric value required.')
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f'{label}: invalid number.') from exc
    if not math.isfinite(result) or (positive and result <= 0):
        raise ValueError(f'{label}: requires a finite' + (' positive' if positive else '') + ' number.')
    return result


def apply_table(project, table, rows, *, expected_fingerprint):
    """Validate the entire table before returning one immutable updated project."""
    if expected_fingerprint != model_fingerprint(project):
        raise ValueError('Model changed since this table was exported. Export a fresh table.')
    original = {r['id']: r for r in table_rows(project, table)}
    submitted = {}
    for row in rows:
        if set(row) != set(COLUMNS[table]):
            raise ValueError('Unexpected or missing table columns.')
        key = row['id']
        if key not in original or key in submitted:
            raise ValueError(f'Unknown or duplicate row ID: {key}.')
        for column in COLUMNS[table]:
            if column not in EDITABLE[table] and row[column] != original[key][column]:
                raise ValueError(f'{key}: {column} is read-only.')
        submitted[key] = row
    if set(submitted) != set(original):
        raise ValueError('Table must include each original row exactly once.')
    resolved = project.resolved_parameters
    updated = project
    if table == 'priors' and resolved is not None:
        priors = []
        for p in resolved.priors:
            row = submitted.get(p.variable_id)
            if row is not None:
                location = _number(row['location'], f'{p.variable_id} location')
                sd = _number(row['sd'], f'{p.variable_id} SD', positive=True)
                if (location, sd) != (p.location, p.scale):
                    p = replace(p, location=location, scale=sd, source='user', source_variance=None,
                                rule_id=None, metadata={**p.metadata, 'manual_override': True})
            priors.append(p)
        updated = replace(project, resolved_parameters=replace(resolved, priors=tuple(priors)))
    elif table == 'observations':
        observations = []
        historical = {i for r in project.result_manifests for i in r.observation_ids}
        for o in project.observations:
            row = submitted[o.id]
            status = s.ObservationStatus(row['status'])
            value = _number(row['value'], f'{o.id} value', optional=status != s.ObservationStatus.OBSERVED)
            if status == s.ObservationStatus.MISSING and value is not None:
                raise ValueError(f'{o.id}: clear the value when marking it missing.')
            if status == s.ObservationStatus.OBSERVED and o.likelihood_distribution == 'truncated_normal' and value < 0:
                raise ValueError(f'{o.id}: negative observation under a non-negative likelihood.')
            if status != o.status and status != s.ObservationStatus.OBSERVED and o.id in historical:
                raise ValueError(f'{o.id}: status belongs to a saved run; use a separate project snapshot.')
            if (status, value) != (o.status, o.value):
                o = replace(o, status=status, value=value)
            observations.append(o)
        updated = replace(project, observations=tuple(observations))
    elif table == 'noise' and resolved is not None:
        noises = []
        for n in resolved.noise_specifications:
            if n.id in submitted:
                sd = _number(submitted[n.id]['sd'], f'{n.id} SD', positive=True)
                if sd != n.fixed_sd:
                    n = replace(n, fixed_sd=sd)
            noises.append(n)
        updated = replace(project, resolved_parameters=replace(resolved, noise_specifications=tuple(noises)))
    if updated == project:
        return project
    updated = refresh_result_status(updated)
    validate_project(updated).raise_for_errors()
    # An inference-ready model must remain ready; drafts may still be edited.
    if validate_for_inference(project).is_valid:
        compile_model(updated)
    return updated


def export_csv(project, table):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=('model_fingerprint', *COLUMNS[table]))
    writer.writeheader()
    fingerprint = model_fingerprint(project)
    for row in table_rows(project, table):
        writer.writerow({'model_fingerprint': fingerprint, **row})
    return out.getvalue().encode('utf-8')


def read_csv(project, table, payload):
    """Strict CSV import; preserve blank versus numeric zero and reject stale files."""
    if not isinstance(payload, bytes) or len(payload) > MAX_CSV_BYTES:
        raise ValueError('CSV exceeds the 2 MB import limit or is not bytes.')
    try:
        reader = csv.DictReader(io.StringIO(payload.decode('utf-8-sig'), newline=''), strict=True)
        if reader.fieldnames != ['model_fingerprint', *COLUMNS[table]]:
            raise ValueError('CSV columns must match the exported template.')
        fingerprint = model_fingerprint(project)
        rows = []
        limit = len(table_rows(project, table))
        for row in reader:
            if len(rows) >= limit or None in row or any(v is None for v in row.values()):
                raise ValueError('Unexpected CSV row count or malformed row.')
            if row.pop('model_fingerprint') != fingerprint:
                raise ValueError('CSV belongs to a different or older model snapshot.')
            rows.append(row)
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError('Invalid UTF-8 CSV file.') from exc
    return rows
