"""Explicit, bounded inference and portable run assembly. No import-time sampling."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from importlib.metadata import version
import json
import os
import signal
import subprocess
import sys

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import truncnorm

from .compiler import compile_model
from .fingerprint import model_fingerprint
from .project_archive import build_project_archive, load_project_archive, extract_result_bundles
from .schema import SamplingConfig, to_primitive, VariableRole, VariableStatus
from .results import save_result_bundle, attach_result_bundle, load_result_bundle, export_result_tables
from .results._compat import group_dataset, group_names, build_inference_data

MAX_LATENT = 80
MAX_ROWS = 300
TIMEOUT_SECONDS = 300


def check_run(project, config):
    plan = compile_model(project)
    if not 1 <= len(plan.variable_ids) <= MAX_LATENT or not 1 <= len(plan.enabled_rows) <= MAX_ROWS:
        raise ValueError(f'Interactive inference requires 1–{MAX_LATENT} latent quantities and 1–{MAX_ROWS} enabled likelihood rows. Larger cases remain available for editing, validation and result inspection.')
    for name, low, high in [('chains',1,4),('draws_per_chain',10,1000),('tune_per_chain',10,1000),('seed',0,2**32-2),('max_treedepth',4,12)]:
        value=getattr(config,name)
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f'{name} must be an integer from {low} to {high}.')
    if config.cores != 1 or config.backend != 'pymc' or config.sampler != 'nuts' or not .8 <= config.target_accept <= .99:
        raise ValueError('Interactive inference requires one worker, PyMC NUTS and target acceptance 0.8–0.99.')
    return plan


def theta_array(idata, ids):
    posterior = group_dataset(idata,'posterior')
    theta = posterior['theta'].transpose('chain','draw','variable_id')
    if tuple(map(str,theta.coords['variable_id'].values)) != tuple(ids):
        raise ValueError('Posterior variable coordinates do not match the run manifest.')
    values=np.asarray(theta.values,dtype=float)
    if not np.isfinite(values).all() or not values.shape[0] or not values.shape[1]:
        raise ValueError('Posterior contains invalid or empty draws.')
    return theta


def conditional_checks(idata, plan, seed):
    """Generate actual conditional predictive draws; balance residuals are not replications."""
    posterior=group_dataset(idata,'posterior')
    theta=theta_array(idata,plan.variable_ids)
    rows=plan.enabled_rows
    ids=tuple(r.id for r in rows)
    loc=posterior['predicted_rows'].transpose('chain','draw','row_id')
    sd=posterior['row_sd'].transpose('chain','draw','row_id')
    for array in (loc,sd):
        if tuple(map(str,array.coords['row_id'].values)) != ids or array.shape[:2]!=theta.shape[:2]:
            raise ValueError('Likelihood rows or sample dimensions do not match the compiled plan.')
    mu=np.asarray(loc.values); sigma=np.asarray(sd.values)
    if not np.isfinite(mu).all() or not np.isfinite(sigma).all() or (sigma<=0).any():
        raise ValueError('Invalid conditional locations or scales.')
    rng=np.random.default_rng(seed)
    obs=[i for i,r in enumerate(rows) if r.kind in ('observation','ratio')]
    bal=[i for i,r in enumerate(rows) if r.kind=='mass_balance']
    groups={g:group_dataset(idata,g) for g in group_names(idata) if g not in ('observed_data','posterior_predictive')}
    if obs:
        samples=np.empty((*mu.shape[:2],len(obs)))
        for j,i in enumerate(obs):
            m,v=mu[:,:,i],sigma[:,:,i]
            samples[:,:,j]=truncnorm.rvs(-m/v,np.inf,loc=m,scale=v,random_state=rng) if rows[i].distribution=='truncated_normal' else rng.normal(m,v)
        if not np.isfinite(samples).all(): raise ValueError('Non-finite predictive draws.')
        coords={'observation_id':[ids[i] for i in obs]}
        groups['observed_data']=xr.Dataset({'observation':(('observation_id',),[rows[i].observed for i in obs])},coords=coords)
        sample_coords={d:theta.coords[d].values for d in ('chain','draw') if d in theta.coords}
        groups['posterior_predictive']=xr.Dataset({'observation':(('chain','draw','observation_id'),samples)},coords={**coords,**sample_coords})
    residuals=[]
    for i in bal:
        residual=mu[:,:,i]-rows[i].observed
        low,high=np.quantile(residual,[.025,.975])
        residuals.append({'constraint_id':ids[i],'mean_residual':float(residual.mean()),'q2.5':float(low),'q97.5':float(high),'rmse':float(np.sqrt(np.mean(residual**2)))})
    return build_inference_data(groups),pd.DataFrame(residuals,columns=['constraint_id','mean_residual','q2.5','q97.5','rmse'])


def network_snapshot(project):
    return {'processes':[{'id':p.id,'name':p.name} for p in project.processes],
            'flows':[{'id':v.id,'source':v.source_process_id,'target':v.target_process_id,'fixed':v.fixed_value} for v in project.variables if v.role==VariableRole.FLOW and v.status!=VariableStatus.STRUCTURAL_ZERO],
            'unit':project.unit_system,'period':project.period}


def assemble_run(project, config, idata, previous=None):
    """Return verified new archive. Failure never mutates the caller's project."""
    plan=check_run(project,config)
    theta=theta_array(idata,plan.variable_ids)
    if theta.shape[:2]!=(config.chains,config.draws_per_chain): raise ValueError('Incomplete sampling run.')
    for j,v in enumerate(plan.priors):
        if v.lower_bound is not None and (theta.values[:,:,j]<v.lower_bound).any(): raise ValueError('Draw outside prior support.')
        if v.upper_bound is not None and (theta.values[:,:,j]>v.upper_bound).any(): raise ValueError('Draw outside prior support.')
    idata,residuals=conditional_checks(idata,plan,config.seed+1)
    run_id='run-'+uuid4().hex
    with TemporaryDirectory(prefix='bamfa-run-') as tmp:
        root=Path(tmp)
        if previous is not None: extract_result_bundles(previous,root)
        run=root/'results'/run_id
        save_result_bundle(idata,run,model_fingerprint=model_fingerprint(project),sampling_settings=to_primitive(config),run_id=run_id,
                           provenance={'origin':'studio-v0.4','network':network_snapshot(project),'predictive_seed':config.seed+1,
                                       'observation_ids':[r.id for r in plan.enabled_rows if r.kind in ('observation','ratio')]})
        export_result_tables(idata,run,max_treedepth=config.max_treedepth)
        residuals.to_csv(run/'mass-balance-residuals.csv',index=False)
        restored,_=load_result_bundle(run,expected_model_fingerprint=model_fingerprint(project))
        theta_array(restored,plan.variable_ids)
        updated=attach_result_bundle(project,run,config)
        payload=build_project_archive(updated,result_directories={r.id:root/'results'/r.id for r in updated.result_manifests})
        return load_project_archive(payload)


def load_run(project, archive, run_id):
    manifest=next((r for r in project.result_manifests if r.id==run_id),None)
    if manifest is None or archive is None: raise ValueError('Run archive not available.')
    with TemporaryDirectory(prefix='bamfa-inspect-') as tmp:
        extract_result_bundles(archive,tmp)
        result,meta=load_result_bundle(Path(tmp)/'results'/run_id,expected_model_fingerprint=manifest.model_fingerprint)
        theta_array(result,manifest.variable_ids)
        return result,meta


def run_isolated(project,config,previous=None):
    """Single explicitly triggered worker, timeout including compilation and export."""
    check_run(project,config)
    from .editor import save_edited_project
    with TemporaryDirectory(prefix='bamfa-worker-') as tmp:
        root=Path(tmp); inp=root/'input.bamfa'; out=root/'output.bamfa'; settings=root/'settings.json'
        inp.write_bytes(save_edited_project(project,previous))
        settings.write_text(json.dumps(to_primitive(config),allow_nan=False),encoding='utf-8')
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',BAMFA_RUN_SAMPLER_SMOKE='0')
        with subprocess.Popen([sys.executable,'-m','core.inference',str(inp),str(settings),str(out)],cwd=Path(__file__).resolve().parents[1],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env,start_new_session=os.name=='posix') as child:
            try: _,err=child.communicate(timeout=TIMEOUT_SECONDS)
            except (subprocess.TimeoutExpired,KeyboardInterrupt) as exc:
                if os.name=='posix': os.killpg(child.pid,signal.SIGKILL)
                else: child.kill()
                child.communicate()
                if isinstance(exc,KeyboardInterrupt): raise
                raise RuntimeError('Inference exceeded the five-minute interactive limit. Reduce model size or sampling settings.') from exc
            if child.returncode: raise RuntimeError('Inference failed: '+'\n'.join(err.splitlines()[-8:]))
        return load_project_archive(out.read_bytes())


def main():
    from .pymc_backend import build_pymc_model,sample_model
    inp,settings,out=map(Path,sys.argv[1:])
    archive=load_project_archive(inp.read_bytes()); project=archive.project
    config=SamplingConfig(**json.loads(settings.read_text()))
    config=replace(config,backend_version=version('pymc'))
    check_run(project,config)
    idata=sample_model(build_pymc_model(project),config,progressbar=False)
    result=assemble_run(project,config,idata,archive)
    from .editor import save_edited_project
    out.write_bytes(save_edited_project(result.project,result))

if __name__=='__main__': main()
