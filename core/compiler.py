"""Compile resolved mass-only Schema v2 models to a backend-neutral plan.

No sampling, dependency upgrades or implicit statistical defaults occur here.
"""
from dataclasses import dataclass
from math import isfinite
from .schema import ModelKind, VariableStatus, ObservationStatus, NoiseSpecification, PriorSpecification
from .validation import validate_for_inference


@dataclass(frozen=True)
class AffineRow:
    coefficients: tuple[float, ...]
    constant: float

    def evaluate(self, values):
        if len(values) != len(self.coefficients):
            raise ValueError('Value vector length does not match compiled variables.')
        return self.constant + sum(a*b for a,b in zip(self.coefficients, values))


@dataclass(frozen=True)
class LikelihoodRow:
    id: str
    kind: str
    observed: float
    distribution: str
    noise_id: str | None
    numerator: AffineRow
    denominator: AffineRow | None = None
    enabled: bool = True

    def predict(self, values):
        value = self.numerator.evaluate(values)
        if self.denominator is not None:
            den = self.denominator.evaluate(values)
            if den == 0:
                raise ZeroDivisionError(f'Ratio {self.id}: zero denominator.')
            value /= den
        if not isfinite(value):
            raise ValueError(f'Non-finite prediction for {self.id}.')
        return value


@dataclass(frozen=True)
class CompiledModel:
    variable_ids: tuple[str, ...]
    priors: tuple[PriorSpecification, ...]
    linear_rows: tuple[LikelihoodRow, ...]
    ratio_rows: tuple[LikelihoodRow, ...]
    noises: tuple[NoiseSpecification, ...]

    @property
    def enabled_rows(self):
        return tuple(r for r in self.linear_rows + self.ratio_rows if r.enabled)


def compile_model(project, *, include_disabled_ratios=False):
    """Use project order for columns and observation/constraint order for rows.

    Fixed values become affine offsets; derived quantities are deliberately
    rejected until their scientific compiler is implemented. Disabled ratios
    may be exported for reference comparison but never become enabled rows.
    """
    if project.model_kind != ModelKind.BAMFA:
        raise NotImplementedError('D05 supports mass-only BaMFA, not BaMEFA inference.')
    validate_for_inference(project).raise_for_errors()
    if any(v.status == VariableStatus.DERIVED for v in project.variables):
        raise NotImplementedError('Derived variables require a later compiler.')
    latent = tuple(v.id for v in project.variables if v.status == VariableStatus.LATENT)
    ix = {v:i for i,v in enumerate(latent)}
    fixed = {v.id: v.fixed_value for v in project.variables if v.status != VariableStatus.LATENT}
    expressions = {e.id:e for e in project.linear_expressions}
    ratios = {r.id:r for r in project.ratio_expressions}
    def affine(eid):
        e = expressions[eid]
        row = [0.0]*len(latent)
        constant = float(e.constant)
        for t in e.terms:
            if t.coefficient_unit is not None:
                raise NotImplementedError('Dimensioned coefficients require a later compiler.')
            if t.variable_id in ix:
                row[ix[t.variable_id]] += t.coefficient
            else:
                constant += t.coefficient * fixed[t.variable_id]
        if not all(isfinite(x) for x in [*row, constant]):
            raise ValueError(f'Non-finite compiled expression {eid}.')
        return AffineRow(tuple(row),constant)
    linear, nonlinear = [], []
    for o in project.observations:
        enabled = o.status == ObservationStatus.OBSERVED
        is_ratio = o.expression_id in ratios
        if not enabled and not (include_disabled_ratios and is_ratio and o.status == ObservationStatus.DISABLED and o.value is not None):
            continue
        if is_ratio:
            r = ratios[o.expression_id]
            num,den = affine(r.numerator_expression_id),affine(r.denominator_expression_id)
            if not any(den.coefficients) and den.constant == 0:
                raise ValueError(f'Ratio {o.id}: identically zero denominator.')
            nonlinear.append(LikelihoodRow(o.id,'ratio',o.value,o.likelihood_distribution,o.noise_specification_id,num,den,enabled))
        else:
            linear.append(LikelihoodRow(o.id,'observation',o.value,o.likelihood_distribution,o.noise_specification_id,affine(o.expression_id)))
    for c in project.constraints:
        if c.enabled:
            linear.append(LikelihoodRow(c.id,c.kind.value,c.target,c.likelihood_distribution,c.noise_specification_id,affine(c.expression_id)))
    p = {p.variable_id:p for p in project.resolved_parameters.priors}
    return CompiledModel(latent,tuple(p[v] for v in latent),tuple(linear),tuple(nonlinear),project.resolved_parameters.noise_specifications)
