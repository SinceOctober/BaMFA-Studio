"""Migrate v0.2/v0.3 Studio models and results to Schema v2 without sampling.

Legacy result arrays are relabelled only after exact model/row alignment.
The legacy source archive is not changed. Unknown per-draw diagnostics are
not reconstructed from aggregate diagnostics.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import zipfile
from dataclasses import dataclass

import numpy as np

from . import schema as s
from .compiler import compile_model
from .expressions import build_mass_balance_expression
from .fingerprint import model_fingerprint
from .project_archive import (LoadedProjectArchive, _read_archive,
                              build_project_archive, load_project_archive)
from .validation import validate_project


@dataclass(frozen=True)
class OpenedProject:
    archive: LoadedProjectArchive
    payload: bytes
    source_schema_version: int
    migrated: bool


def _pid(i):
    return f'P{i}'


def _fixed_noise(row_id, kind, sd):
    return s.NoiseSpecification('noise:' + row_id, (row_id,), kind,
                                s.NoiseDistribution.FIXED, scope='fixed', fixed_sd=float(sd))


def migrate_legacy_model(model: dict, *, name: str, source_sha256: str | None = None) -> s.Project:
    """Convert the v0.3 dictionary; retain row/column order and prior SDs."""
    import model as legacy
    design = legacy.design(model)
    process = tuple(s.Process(_pid(p['id']), p['name'], p['id']) for p in model['processes'])
    variables, priors, expressions, observations, constraints, noises = [], [], [], [], [], []
    labels = []
    for p in model['processes']:
        if p['stock']:
            labels.append((s.Variable.stock_change(id=f'S_{p["id"]}', process_id=_pid(p['id']), unit=model['unit']), legacy.stock_key(p['id']), model['stocks'][str(p['id'])], 'normal'))
    for f in model['flows']:
        a,b = f['source'],f['target']
        labels.append((s.Variable.mass_flow(id=f'U_{a}_{b}', source_process_id=_pid(a), target_process_id=_pid(b), unit=model['unit']), legacy.flow_key(a,b), f, 'truncated_normal'))
    for variable, old_key, row, distribution in labels:
        variables.append(variable)
        priors.append(s.PriorSpecification('prior:'+variable.id, variable.id, distribution,
                       float(row['mu']), float(row['sigma']), lower_bound=0.0 if distribution=='truncated_normal' else None,
                       source='legacy-studio', profile_id='native-bamfa', profile_version='1.0.0'))
        if row['observed'] is not None:
            eid, oid = 'expr:'+variable.id, 'obs:'+variable.id
            expressions.append(s.LinearExpression(eid,(s.LinearTerm(variable.id),),model['unit'], label=old_key))
            noise = _fixed_noise(oid,'observation',row['tau']); noises.append(noise)
            observations.append(s.Observation(oid,eid,float(row['observed']),model['unit'],
                                likelihood_distribution=distribution, noise_specification_id=noise.id,label=old_key))
    for p in model['processes']:
        if p['balance']:
            pid = _pid(p['id']); cid = 'balance:'+pid
            expression = build_mass_balance_expression(pid,variables,expression_id='expr:'+cid,unit=model['unit'])
            expressions.append(expression)
            noise = _fixed_noise(cid,'constraint',p['balance_sd']); noises.append(noise)
            constraints.append(s.PhysicalConstraint(cid,expression.id,0.0,model['unit'],s.ConstraintKind.MASS_BALANCE,
                               noise_specification_id=noise.id,process_id=pid,label=f'{pid} mass balance'))
    old_fp=legacy.fingerprint(model)
    project=s.Project('legacy-'+old_fp[:24],name,s.ModelKind.BAMFA,model['unit'],model['period'],process,tuple(variables),
                      linear_expressions=tuple(expressions),observations=tuple(observations),constraints=tuple(constraints),
                      resolved_parameters=s.ResolvedModelParameters('native-bamfa','1.0.0',tuple(priors),tuple(noises)),
                      metadata={'migration':'studio-v1-to-v2','legacy_model_fingerprint':old_fp,
                                'legacy_variable_names':list(design['keys']), 'legacy_next_id':model['next_id'],
                                'legacy_source_sha256':source_sha256})
    validate_project(project).raise_for_errors()
    # A v1 draft with no likelihood is valid to open/save, but not to sample.
    if len(design['Y']):
        _assert_equivalent(project, design)
    return project


def _assert_equivalent(project, old):
    plan=compile_model(project)
    ids=tuple(v.id for v in project.variables)
    if plan.variable_ids!=ids or tuple(project.metadata['legacy_variable_names'])!=tuple(old['keys']):
        raise ValueError('Legacy variable order changed during migration.')
    rows=plan.enabled_rows
    if len(rows)!=len(old['Y']) or plan.ratio_rows or any(r.numerator.constant != 0 for r in rows):
        raise ValueError('Legacy likelihood row structure changed during migration.')
    noise={n.id:n for n in plan.noises}
    pairs=[(np.asarray([r.numerator.coefficients for r in rows]),old['X']),
           (np.asarray([r.observed for r in rows]),old['Y']),
           (np.asarray([noise[r.noise_id].fixed_sd for r in rows]),old['tau']),
           (np.asarray([p.location for p in plan.priors]),old['mu']),
           (np.asarray([p.scale for p in plan.priors]),old['sigma'])]
    if any(not np.array_equal(a,b) for a,b in pairs):
        raise ValueError('Legacy design matrix or statistical parameters changed during migration.')
    expected=tuple('truncated_normal' if k=='flow' else 'normal' for k in old['kinds'])
    if tuple(r.distribution for r in rows)!=expected:
        raise ValueError('Legacy likelihood distributions changed during migration.')
    return plan


def _preflight_v1(files):
    """Bound nested NPZ decompression before the old loader reads arrays."""
    import model as legacy
    if 'results/posterior.npz' not in files:
        return
    if len(files.get('model.json',b''))>2*1024*1024:
        raise ValueError('Legacy model exceeds the size limit.')
    model=json.loads(files['model.json']); old=legacy.design(model)
    meta=json.loads(files['results/metadata.json']); settings=meta['settings']
    c,d,t=(settings[k] for k in ('chains','draws_per_chain','tune_per_chain'))
    legacy.validate_settings(d,t,c)
    v,r=len(old['keys']),len(old['Y'])
    if meta.get('variable_names')!=old['keys'] or meta.get('observation_names')!=old['labels']:
        raise ValueError('Legacy result labels do not align with the model.')
    shapes={'samples':(c*d,v),'chain_samples':(c,d,v),'rep':(c*d,r),'diagnostics':(v,3),'divergences':None}
    with zipfile.ZipFile(io.BytesIO(files['results/posterior.npz'])) as z:
        entries=z.infolist(); names=[e.filename for e in entries]
        if len(names)!=len(shapes) or set(names)!={k+'.npy' for k in shapes}:
            raise ValueError('Unexpected or duplicate legacy posterior arrays.')
        if sum(e.file_size for e in entries)>150*1024*1024:
            raise ValueError('Legacy posterior exceeds the uncompressed limit.')
        for e in entries:
            key=e.filename[:-4]
            with z.open(e) as f:
                version=np.lib.format.read_magic(f)
                if version==(1,0): shape, _, dtype=np.lib.format.read_array_header_1_0(f)
                elif version==(2,0): shape, _, dtype=np.lib.format.read_array_header_2_0(f)
                else: raise ValueError('Unsupported legacy array header version.')
                if dtype.kind not in 'biuf' or dtype.itemsize>8:
                    raise ValueError('Legacy posterior must contain supported numeric arrays.')
                if (shape!=shapes[key] if key!='divergences' else shape not in ((),(1,))):
                    raise ValueError('Legacy posterior array shape does not match model/settings.')
                if f.tell()+math.prod(shape)*dtype.itemsize!=e.file_size:
                    raise ValueError('Legacy posterior array header and byte size disagree.')


def _convert_legacy_result(project, model, result, destination):
    import model as legacy
    import xarray as xr
    from .results import save_result_bundle, attach_result_bundle
    from .results._compat import build_inference_data
    old=legacy.design(model); plan=_assert_equivalent(project,old)
    data=result['res']; c,d,t=result['settings']
    chain=np.asarray(data['chain_samples']); predictive=np.asarray(data['rep']).reshape(c,d,len(old['Y']))
    if not np.array_equal(chain.reshape(c*d,-1),data['samples']):
        raise ValueError('Legacy flattened draws differ from the saved chain array.')
    reported_divergences=np.asarray(data['divergences']).reshape(-1)[0]
    if not np.isfinite(reported_divergences) or not 0<=reported_divergences<=c*d or int(reported_divergences)!=reported_divergences:
        raise ValueError('Invalid legacy aggregate divergence count.')
    variables=list(plan.variable_ids); row_ids=[row.id for row in plan.enabled_rows]
    datasets={
        'posterior':xr.Dataset({'theta':(('chain','draw','variable_id'),chain)},coords={'variable_id':variables}),
        'observed_data':xr.Dataset({'legacy_rows':(('row_id',),old['Y'])},coords={'row_id':row_ids}),
        'posterior_predictive':xr.Dataset({'legacy_rows':(('chain','draw','row_id'),predictive)},coords={'row_id':row_ids}),
        'legacy_diagnostics':xr.Dataset({'reported_diagnostics':(('variable_id','diagnostic'),np.asarray(data['diagnostics'])),
                                        'reported_divergences':((),int(np.asarray(data['divergences']).reshape(-1)[0]))},
                                        coords={'variable_id':variables,'diagnostic':['r_hat','ess_bulk','ess_tail']})}
    # The legacy file records only chain/draw/tune. Other fields below are
    # v0.3 code defaults required by Schema v2, NOT recovered run evidence.
    run_id='legacy-'+project.metadata['legacy_model_fingerprint'][:24]
    provenance={'origin':'legacy-studio-v0.3','original_model_fingerprint':result['fingerprint'],
                'original_archive_sha256':project.metadata['legacy_source_sha256'],
                'original_saved_at':result.get('saved_at'),'software_versions':{},'legacy_row_names':old['labels'],
                'legacy_variable_names':old['keys'],'reported_divergences':int(np.asarray(data['divergences']).reshape(-1)[0]),
                'unrecorded_settings':['seed','target_accept','cores','max_treedepth','backend_version'],
                'note':'Migrated historical samples; not a new v2 inference. Per-draw sample_stats are unavailable.'}
    config=s.SamplingConfig('sampling-'+run_id,chains=c,draws_per_chain=d,tune_per_chain=t,cores=1,
                            metadata={'origin':'legacy-studio-v0.3','unrecorded_fields':provenance['unrecorded_settings']})
    run_dir=destination/run_id
    save_result_bundle(build_inference_data(datasets),run_dir,model_fingerprint=model_fingerprint(project),run_id=run_id,
                       sampling_settings={'chains':c,'draws_per_chain':d,'tune_per_chain':t},provenance=provenance)
    return attach_result_bundle(project,run_dir,config),{run_id:run_dir}


def open_project_file(payload: bytes, filename: str) -> OpenedProject:
    """Open native v2, or migrate v1/v0.2 into a new native archive in memory."""
    import project_io as legacy_io
    suffix=Path(filename).suffix.lower()
    if suffix=='.bamfa':
        files=_read_archive(payload)
        manifest=json.loads(files.get('manifest.json',b'{}'))
        if not isinstance(manifest,dict) or manifest.get('format')!='bamfa-studio-project':
            raise ValueError('Not a BaMFA Studio project.')
        version=manifest.get('schema_version')
        if type(version) is not int: raise ValueError('Invalid project schema version.')
        if version==2:
            return OpenedProject(load_project_archive(payload),payload,2,False)
        if version!=1: raise ValueError(f'Unsupported schema version: {version}.')
        try:
            _preflight_v1(files)
        except (KeyError,TypeError,AttributeError,EOFError,zipfile.BadZipFile) as exc:
            raise ValueError('Invalid legacy posterior metadata or archive.') from exc
    elif suffix=='.json':
        if len(payload)>legacy_io.MAX_MODEL_BYTES: raise ValueError('Legacy JSON exceeds the model size limit.')
        version=0
    else:
        raise ValueError('Use a .bamfa project or legacy v0.2 .json model.')
    model,metadata=legacy_io.load_project_file(payload,filename)
    project=migrate_legacy_model(model,name=metadata['project_name'],source_sha256=hashlib.sha256(payload).hexdigest())
    with tempfile.TemporaryDirectory(prefix='bamfa-migrate-') as tmp:
        directories={}
        if metadata.get('result') is not None:
            project,directories=_convert_legacy_result(project,model,metadata['result'],Path(tmp))
        converted=build_project_archive(project,result_directories=directories)
    return OpenedProject(load_project_archive(converted),converted,version,True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path); parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    opened=open_project_file(args.source.read_bytes(),args.source.name)
    if not opened.migrated: parser.error('Source is already Schema v2.')
    if args.destination.suffix.lower()!='.bamfa': parser.error('Destination must end in .bamfa.')
    with args.destination.open('xb') as f: f.write(opened.payload)
    print(f'Migrated {opened.archive.project.name}: {len(opened.archive.project.variables)} variables; {len(opened.archive.project.result_manifests)} historical runs. No sampling executed.')

if __name__=='__main__': main()
