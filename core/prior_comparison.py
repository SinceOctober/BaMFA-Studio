"""Independent prior SD scenarios, with verified model/result provenance."""
from dataclasses import replace
import io
import json
import math
import zipfile
import pandas as pd

from .batch_editor import table_rows, apply_table
from .editor import save_edited_project
from .fingerprint import model_fingerprint, refresh_result_status
from .inference import load_run, theta_array
from .compiler import compile_model
from .project_archive import load_project_archive
from .result_view import interval_overview, quantity_summary
from .schema import to_primitive

DEFAULT_FACTORS=(1., .5, .75, 1.5, 2.)
MAX_COMPARISON_BYTES=100 * 1024 * 1024
SETTING_FIELDS=('backend','sampler','seed','chains','draws_per_chain','tune_per_chain','target_accept','max_treedepth','cores')


def scenario_project(base, factor, label):
    """New model-only snapshot; no shared result history or mutation of base."""
    if isinstance(factor,bool) or not isinstance(factor,(int,float)) or not math.isfinite(factor) or not .1<=factor<=10:
        raise ValueError('Prior SD factor must be finite and between 0.1 and 10.')
    if label not in ('P1','P2','P3','P4','P5'):
        raise ValueError('Invalid scenario label.')
    p=replace(base,name=f'{base.name} · {label}',result_manifests=(),sampling_configs=())
    rows=table_rows(p,'priors')
    if not rows:
        raise ValueError('No editable Normal or Truncated Normal priors.')
    for r in rows: r['sd']*=factor
    return refresh_result_status(apply_table(p,'priors',rows,expected_fingerprint=model_fingerprint(p)))


def scenario_models(base, factors):
    factors=tuple(factors)
    if not 1<=len(factors)<=5 or factors[0]!=1:
        raise ValueError('Use one to five scenarios; P1 must have SD factor 1.')
    if any(isinstance(f,bool) or not isinstance(f,(int,float)) or not math.isfinite(f) for f in factors): raise ValueError('Invalid SD factors.')
    if len(set(factors))!=len(factors): raise ValueError('Scenario SD factors must be distinct.')
    return {f'P{i+1}':scenario_project(base,f,f'P{i+1}') for i,f in enumerate(factors)}


def verified_record(expected, config, payload):
    """Require a single current run on the expected model and common settings."""
    archive=load_project_archive(payload)
    p=archive.project
    if model_fingerprint(p)!=model_fingerprint(expected) or len(p.result_manifests)!=1:
        raise ValueError('Scenario archive must match the expected model and contain one run.')
    run=p.result_manifests[0]
    if run.status!='current': raise ValueError('Scenario run is not current.')
    actual=next(c for c in p.sampling_configs if c.id==run.sampling_config_id)
    if any(getattr(config,k)!=getattr(actual,k) for k in SETTING_FIELDS):
        raise ValueError('Scenario sampling settings differ from the comparison settings.')
    # No sampling during import or inspection. Check the exact saved coordinates.
    if tuple(run.variable_ids)!=tuple(compile_model(expected).variable_ids): raise ValueError('Scenario variable order differs from compiled model.')
    idata,_=load_run(p,archive,run.id)
    if theta_array(idata,run.variable_ids).shape[:2]!=(config.chains,config.draws_per_chain): raise ValueError('Scenario draw dimensions do not match sampling settings.')
    intervals=interval_overview(idata,run.variable_ids,run.variable_ids)
    intervals['width']=intervals.upper-intervals.lower
    _,_,metrics=quantity_summary(idata,run.variable_ids,actual.max_treedepth)
    residual=archive.result_files.get(f'results/{run.id}/mass-balance-residuals.csv')
    balance=pd.read_csv(io.BytesIO(residual)) if residual else pd.DataFrame()
    return {'payload':payload,'fingerprint':run.model_fingerprint,'run_id':run.id,'backend_version':actual.backend_version,
            'intervals':intervals,'metrics':metrics,'balance':balance}


def comparison_tables(records):
    if not records: return pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    intervals=[]; diagnostics=[]; residuals=[]
    for label,r in records.items():
        intervals.append(r['intervals'].assign(scenario=label))
        diagnostics.append({'scenario':label,**r['metrics']})
        if not r['balance'].empty: residuals.append(r['balance'].assign(scenario=label))
    return pd.concat(intervals,ignore_index=True),pd.DataFrame(diagnostics),pd.concat(residuals,ignore_index=True) if residuals else pd.DataFrame()


def comparison_zip(base, factors, config, records):
    models=scenario_models(base,factors)
    if not set(records)<=set(models): raise ValueError('Unexpected scenario.')
    if any(r['fingerprint']!=model_fingerprint(models[k]) for k,r in records.items()): raise ValueError('Scenario record does not match frozen model.')
    if sum(len(r['payload']) for r in records.values())>MAX_COMPARISON_BYTES:
        raise ValueError('Comparison exceeds 100 MiB; download scenario projects separately.')
    entries={'baseline.bamfa':save_edited_project(models['P1']), 'comparison.json':json.dumps({'baseline_fingerprint':model_fingerprint(base),'factors':dict(zip(models,factors)),'sampling_settings':to_primitive(config),'completed':{k:{'fingerprint':r['fingerprint'],'run_id':r['run_id'],'backend_version':r['backend_version']} for k,r in records.items()}},indent=2,allow_nan=False).encode()}
    for label,p in models.items():
        entries[f'scenarios/{label}.bamfa']=records[label]['payload'] if label in records else save_edited_project(p)
    for name,table in zip(('intervals','diagnostics','mass-balance-residuals'),comparison_tables(records)):
        entries[name+'.csv']=table.to_csv(index=False).encode()
    entries['README.md']=b'# Prior comparison\nOpen baseline.bamfa to recover the baseline model. Each scenarios/Pn.bamfa contains its exact model and, if completed, its saved run. Open individually via Project; no sampling is needed to inspect completed runs. comparison.json records the SD factors and common settings. To reconstruct the comparison UI, open baseline.bamfa, create a comparison with the saved factors/settings, then import each completed scenario. CSV files compare only completed runs. Inspect diagnostics; completion does not establish convergence.\n'
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,data in entries.items(): z.writestr(name,data)
    return buf.getvalue()
