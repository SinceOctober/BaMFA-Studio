"""Local-only reference verification; original datasets and audit files are not bundled."""
import argparse
import csv
from math import isclose
from pathlib import Path
from .compiler import compile_model
from .legacy_import import import_aluminium, import_wood
from .schema import VariableStatus, NoiseDistribution


def compare(project, reference_file):
    import numpy as np
    c=compile_model(project,include_disabled_ratios=True)
    linear=c.linear_rows; ratios=c.ratio_rows
    # Preserve both active and disabled ratio rows for comparison only.
    actual={
        'active':[v.metadata['legacy_index'] for v in project.variables if v.status==VariableStatus.LATENT],
        'X':[r.numerator.coefficients for r in linear], 'y':[r.observed for r in linear],
        'ratio_top':[r.numerator.coefficients for r in ratios],
        'ratio_bottom':[r.denominator.coefficients for r in ratios],
        'ratio':[r.observed for r in ratios],
        'prior_location':[p.location for p in c.priors],
        'prior_variance':[p.variance for p in c.priors],
        'stock_rows':[i for i,r in enumerate(linear) if r.id.startswith('stock:')],
        'flow_rows':[i for i,r in enumerate(linear) if r.id.startswith('flow:')],
        'balance_rows':[i for i,r in enumerate(linear) if r.kind=='mass_balance'],
    }
    with np.load(reference_file,allow_pickle=False) as ref:
        for key,values in actual.items():
            if key=='prior_variance':
                np.testing.assert_allclose(values,ref[key],rtol=1e-14,atol=1e-14,err_msg=key)
            else:
                np.testing.assert_array_equal(values,ref[key],err_msg=key)
            print(f'  PASS {key}: {np.shape(values)}')
    print(f'  Enabled rows: {len(c.enabled_rows)}; ratio observations enabled: {sum(r.enabled for r in ratios)}')
    return c


def compare_noise(project, reference_csv):
    """Compare the resolved observation/constraint SDs and likelihood families."""
    c = compile_model(project)
    noises = {n.id: n for n in c.noises}
    mode = project.metadata['noise_mode']
    with Path(reference_csv).open(newline='', encoding='utf-8') as f:
        records = list(csv.DictReader(f))
    if len(records) != len(c.enabled_rows):
        raise AssertionError('Likelihood row count differs.')
    for record in records:
        rows = c.ratio_rows if record['row_type'] == 'ratio' else c.linear_rows
        row = rows[int(record['matrix_row'])]
        n = noises[row.noise_id]
        def check(actual, expected, field):
            if not isclose(actual, float(expected), rel_tol=1e-14, abs_tol=1e-14):
                raise AssertionError(f'{row.id}: {field} differs.')
        check(row.observed, record['observed'], 'observed')
        if row.distribution != record['distribution']:
            raise AssertionError(f'{row.id}: distribution differs.')
        if mode == 'fixed' or record['hierarchical_sd_distribution'] == 'fixed':
            if n.distribution != NoiseDistribution.FIXED:
                raise AssertionError(f'{row.id}: expected fixed SD.')
            check(n.fixed_sd, record['fixed_sd'], 'SD')
        else:
            if n.distribution != NoiseDistribution.INVERSE_GAMMA:
                raise AssertionError(f'{row.id}: expected inverse-gamma SD.')
            check(n.alpha, record['alpha'], 'alpha')
            check(n.beta, record['beta'], 'beta')
            expected_scope = 'shared' if record['noise_scope'] == 'shared_balance' else 'per_observation'
            if n.scope != expected_scope:
                raise AssertionError(f'{row.id}: noise sharing differs.')
    if mode == 'hierarchical' and project.project_id == 'aluminium':
        balance_ids = {row.noise_id for row in c.linear_rows if row.kind == 'mass_balance'}
        if len(balance_ids) != 1:
            raise AssertionError('Aluminium balance SD must be one shared variable.')
    print(f'  PASS {mode} noise and likelihood families: {len(records)} rows')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--aluminium-dir',type=Path,required=True)
    p.add_argument('--wood-workbook',type=Path,required=True)
    p.add_argument('--audit-dir',type=Path,required=True,help='Directory containing aluminium/ and wood/ reference_arrays.npz')
    p.add_argument('--aluminium-unit',required=True,help='Original model computational mass unit; no conversion is applied.')
    p.add_argument('--wood-unit',required=True,help='Original model computational mass unit; no conversion is applied.')
    args=p.parse_args()
    for case,project in [('aluminium',import_aluminium(args.aluminium_dir,model_unit=args.aluminium_unit)),('wood',import_wood(args.wood_workbook,model_unit=args.wood_unit))]:
        print(case)
        compare(project,args.audit_dir/case/'reference_arrays.npz')
    for case, loader in [('aluminium', lambda mode: import_aluminium(args.aluminium_dir, model_unit=args.aluminium_unit, ratios_enabled=True, noise_mode=mode)), ('wood', lambda mode: import_wood(args.wood_workbook, model_unit=args.wood_unit, ratios_enabled=True, noise_mode=mode))]:
        print(case + ' (ratio-enabled comparison)')
        for mode in ('fixed', 'hierarchical'):
            compare_noise(loader(mode), args.audit_dir/case/'likelihood_parameters.csv')
    print('Reference matrix and parameter checks passed. No sampling was run.')

if __name__=='__main__': main()
