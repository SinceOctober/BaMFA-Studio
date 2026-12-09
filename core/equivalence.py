"""D06 scientific equivalence: independent PyMC 5 reference port and matched runs.

The reference graph uses audited legacy arrays, not Studio's model compiler.
It is a port of the supplied reference formulas, not execution of PyMC3.
Private inputs and outputs must stay outside the public repository.
"""
import argparse
import csv
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm
from .compiler import compile_model
from .legacy_import import import_aluminium, import_wood
from .logp_check import compare_factors, _reference_density
from .pymc_backend import build_pymc_model, sample_model
from .reference_check import compare
from .schema import SamplingConfig


def load_reference(directory):
    with np.load(directory / 'reference_arrays.npz', allow_pickle=False) as data:
        ref = {k: data[k] for k in data.files}
    with (directory / 'likelihood_parameters.csv').open(newline='', encoding='utf8') as f:
        records = list(csv.DictReader(f))
    return ref, records


def reference_graph(case, ref, mode, ratios, *, transformed=True):
    """Independent vector blocks: original stock/flow split, original SD rules.

    No project, compiled rows or resolved Studio parameters enter this function.
    Return model and factor descriptions (names, kind, original array indices).
    """
    import pymc as pm
    m = {'aluminium':46, 'wood':67}[case]
    active = ref['active']; stocks = np.flatnonzero(active < m); flows = np.flatnonzero(active >= m)
    if not np.array_equal(np.r_[stocks, flows], np.arange(len(active))):
        raise ValueError('Reference columns must be ordered stocks then flows.')
    if mode not in ('fixed','hierarchical'): raise ValueError(mode)
    opts = {} if transformed else {'transform':None}
    blocks = []
    with pm.Model() as model:
        stock = pm.Normal('stocks', mu=ref['prior_location'][stocks], sigma=np.sqrt(ref['prior_variance'][stocks]), **opts)
        flow = pm.TruncatedNormal('flows', mu=ref['prior_location'][flows], sigma=np.sqrt(ref['prior_variance'][flows]), lower=0., **opts)
        blocks.extend([('stocks','prior',stocks),('flows','prior',flows)])
        X=ref['X']; pred=pm.math.dot(X[:,stocks],stock)+pm.math.dot(X[:,flows],flow)
        for label, indices in [('stock',ref['stock_rows']),('flow',ref['flow_rows']),('balance',ref['balance_rows'])]:
            obs=ref['y'][indices]
            sd= (.05 if case=='aluminium' else .5) if label=='balance' else np.maximum(np.abs(obs)/10,.1)
            if mode=='hierarchical' and (label!='balance' or case=='aluminium'):
                name='sd_'+label
                sd=pm.InverseGamma(name,alpha=4.,beta=3.*sd,**opts)
                blocks.append((name,'noise',indices[:1] if label=='balance' else indices))
            name='obs_'+label
            kw=dict(mu=pred[indices],sigma=sd,observed=obs)
            if label=='flow': pm.TruncatedNormal(name,lower=0.,**kw)
            else: pm.Normal(name,**kw)
            blocks.append((name,'likelihood',indices))
        if ratios:
            n=ref['ratio_top']; d=ref['ratio_bottom']
            ratio=(pm.math.dot(n[:,stocks],stock)+pm.math.dot(n[:,flows],flow))/(pm.math.dot(d[:,stocks],stock)+pm.math.dot(d[:,flows],flow))
            sd=np.maximum(.1*ref['ratio'],.01); ix=np.arange(len(sd))
            if mode=='hierarchical':
                sd=pm.InverseGamma('sd_ratio',alpha=4.,beta=3.*sd,**opts)
                blocks.append(('sd_ratio','noise_ratio',ix))
            pm.Normal('obs_ratio',mu=ratio,sigma=sd,observed=ref['ratio'])
            blocks.append(('obs_ratio','likelihood_ratio',ix))
    return model, blocks


def block_ids(block, plan):
    _,kind,ix=block
    if kind=='prior': return [plan.variable_ids[j] for j in ix]
    rows=plan.ratio_rows if kind.endswith('_ratio') else plan.linear_rows
    return [rows[j].noise_id if kind.startswith('noise') else rows[j].id for j in ix]


def reference_point(model, blocks, plan, values, noise, *, transformed):
    out={}
    for block in blocks:
        name,kind,_=block
        if not (kind=='prior' or kind.startswith('noise')): continue
        ids=block_ids(block,plan); source=values if kind=='prior' else noise
        a=np.array([source[i] for i in ids],dtype=float)
        if transformed and (name=='flows' or kind.startswith('noise')): a=np.log(a)
        rv=model[name]; vv=model.rvs_to_values[rv]
        # Original Aluminium's balance SD is scalar, not a length-one vector.
        out[vv.name]=a[0] if rv.ndim==0 else a
    return out


def reference_factors(model, blocks, plan):
    fn=model.compile_logp(vars=[model[b[0]] for b in blocks],jacobian=False,sum=False)
    def evaluate(values, noise):
        result=fn(reference_point(model,blocks,plan,values,noise,transformed=False)); out={}
        for block, raw in zip(blocks,result,strict=True):
            kind=block[1].removesuffix('_ratio')
            for i,v in zip(block_ids(block,plan),np.asarray(raw).reshape(-1),strict=True):
                key=(kind,i)
                if key in out: raise ValueError(f'Duplicate reference factor {key}')
                out[key]=float(v)
        if plan.ratio_rows and any(r.enabled for r in plan.ratio_rows): out['domain','ratio_domain']=0.
        return out
    return evaluate


def points(case, ref, count):
    """Deterministic interior probes; stress test several scales, not posterior draws."""
    m={'aluminium':46,'wood':67}[case]
    mu=ref['prior_location']; sd=np.sqrt(ref['prior_variance']); active=ref['active']
    for k in range(count):
        rng=np.random.default_rng(4100+k)
        scale=(.25,.7,1.,1.4,3.)[k%5]
        vec=np.where(active<m,mu+rng.normal(0,.2,len(mu))*sd*scale,
                     np.maximum(.001,np.abs(mu)+.15*sd)*rng.uniform(.5,1.5,len(mu))*scale)
        yield vec,scale


def graph_check(case, project, ref, records, mode, ratios, count=5):
    plan=compile_model(project,include_disabled_ratios=True)
    studio=build_pymc_model(project,transformed=False)
    sf=studio.compile_physical_logp()
    legacy,blocks=reference_graph(case,ref,mode,ratios,transformed=False)
    lf=reference_factors(legacy,blocks,plan)
    st=build_pymc_model(project); lt,lb=reference_graph(case,ref,mode,ratios)
    st_no=st.model.compile_logp(jacobian=False); st_yes=st.model.compile_logp(jacobian=True)
    lt_no=lt.compile_logp(jacobian=False); lt_yes=lt.compile_logp(jacobian=True)
    max_factor=max_total=0.; n=0
    for vec,scale in points(case,ref,count):
        values=dict(zip(plan.variable_ids,vec,strict=True))
        expected,noise=_reference_density(ref,records,case,plan,vec,scale,mode,ratios)
        a=sf(values,noise); b=lf(values,noise)
        max_factor=max(max_factor,compare_factors(a,expected),compare_factors(b,expected),compare_factors(a,b))
        # These reference families have only lower-zero and log-SD transforms.
        jac=sum(math.log(x) for x in vec[ref['active']>=({'aluminium':46,'wood':67}[case])])+sum(math.log(x) for x in noise.values())
        total=math.fsum(expected.values()); sp=st.sampling_point(values,noise); lp=reference_point(lt,lb,plan,values,noise,transformed=True)
        for fun,point,target in [(st_no,sp,total),(lt_no,lp,total),(st_yes,sp,total+jac),(lt_yes,lp,total+jac)]:
            got=float(fun(point)); delta=abs(got-target)
            if not math.isclose(got,target,rel_tol=1e-9,abs_tol=1e-6): raise AssertionError(f'Total logp: {got} != {target}')
            max_total=max(max_total,delta)
        n+=len(expected)
    return dict(case=case,noise=mode,ratios=ratios,points=count,factors_per_comparison=n,max_factor_abs_error=max_factor,max_total_abs_error=max_total,status='passed')


def sha256(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def write_json(path,obj):
    temp=path.with_suffix(path.suffix+'.tmp'); temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8'); temp.replace(path)


def arrays(trace, plan, blocks=None):
    """Canonical posterior (chains, draws, ID), with explicit alignment."""
    post=trace.posterior
    if blocks is None:
        theta=post['theta'].transpose('chain','draw','variable_id')
        if tuple(theta.coords['variable_id'].values)!=plan.variable_ids: raise ValueError('Studio posterior ID order differs.')
        out={i:np.asarray(theta)[...,j] for j,i in enumerate(plan.variable_ids)}
        if 'random_sd' in post:
            a=post['random_sd'].transpose('chain','draw','noise_id')
            out.update({i:np.asarray(a)[...,j] for j,i in enumerate(a.coords['noise_id'].values)})
        return out
    out={}
    for block in blocks:
        name,kind,_=block
        if kind!='prior' and not kind.startswith('noise'): continue
        a=post[name]; dims=[d for d in a.dims if d not in ('chain','draw')]
        a=np.asarray(a.transpose('chain','draw',*dims)); a=a.reshape(*a.shape[:2],-1)
        for j,i in enumerate(block_ids(block,plan)): out[i]=a[...,j]
    return out


def empirical_hdi(values, probability=.95):
    """Shortest contiguous empirical interval (order statistics)."""
    x=np.sort(np.asarray(values,dtype=float).reshape(-1))
    if not 0<probability<1 or len(x)<2 or not np.isfinite(x).all(): raise ValueError('Invalid HDI input.')
    k=min(len(x)-1,max(1,int(math.floor(probability*len(x)))))
    j=int(np.argmin(x[k:]-x[:-k]))
    return float(x[j]),float(x[j+k])


def compare_summary(a,b,*,margin=.1,alpha=.05):
    """Mean equivalence screen in pooled posterior SD units; not a distribution proof."""
    import arviz as az
    if a.keys()!=b.keys() or not a: raise ValueError('Posterior IDs differ or empty.')
    z=float(norm.ppf(1-alpha/(2*len(a))))
    rows=[]
    for i in a:
        x,y=np.asarray(a[i]),np.asarray(b[i])
        if x.ndim!=2 or y.ndim!=2 or not np.isfinite(x).all() or not np.isfinite(y).all(): raise ValueError(f'Invalid draws: {i}')
        def stats(v):
            h=empirical_hdi(v)
            return dict(mean=float(v.mean()),sd=float(v.std(ddof=1)),hdi_low=float(h[0]),hdi_high=float(h[1]),rhat=float(az.rhat(v)),ess_bulk=float(az.ess(v,method='bulk')),ess_tail=float(az.ess(v,method='tail',prob=(.05,.95))),mcse=float(az.mcse(v,method='mean')),mcse_sd=float(az.mcse(v,method='sd')))
        s,t=stats(x),stats(y); pooled=math.sqrt((s['sd']**2+t['sd']**2)/2)
        diff=t['mean']-s['mean']; mcse=math.hypot(s['mcse'],t['mcse'])
        diagnostic=all(math.isfinite(v) for d in (s,t) for v in d.values()) and max(s['rhat'],t['rhat'])<=1.01 and min(s['ess_bulk'],t['ess_bulk'],s['ess_tail'],t['ess_tail'])>=400
        bound=abs(diff)+z*mcse
        verdict='inconclusive_diagnostics' if not diagnostic else ('inconclusive_constant' if pooled==0 else ('within_mean_margin' if bound<=margin*pooled else ('outside_mean_margin' if abs(diff)-z*mcse>margin*pooled else 'inconclusive_precision')))
        rows.append(dict(id=i,**{'reference_'+k:v for k,v in s.items()},**{'studio_'+k:v for k,v in t.items()},difference=diff,combined_mcse=mcse,pooled_sd=pooled,simultaneous_z=z,mean_margin_sd=margin,standardised_mean_difference=diff/pooled if pooled>0 else float('nan'),sd_ratio=t['sd']/s['sd'] if s['sd']>0 else float('nan'),hdi_overlap=max(0.,min(s['hdi_high'],t['hdi_high'])-max(s['hdi_low'],t['hdi_low'])),verdict=verdict))
    return rows


def predictive_report(ref, plan, av, bv, a, b, case, mode, ratios, seed):
    """Draw conditional observations independently; balance residuals are separate.

    PPC is descriptive, not a hypothesis test of model equivalence. For
    truncated flow likelihoods sample from the actual truncated distribution.
    """
    from scipy.stats import truncnorm
    rows=[]
    for label, indices in [('stock',ref['stock_rows']),('flow',ref['flow_rows']),('balance',ref['balance_rows']),('ratio',np.arange(len(ref['ratio'])) if ratios else [])]:
        for j in indices:
            is_ratio=label=='ratio'; r=(plan.ratio_rows if is_ratio else plan.linear_rows)[j]
            y=float(ref['ratio'][j] if is_ratio else ref['y'][j])
            sd0=max(.1*y,.01) if is_ratio else ((.05 if case=='aluminium' else .5) if label=='balance' else max(abs(y)/10,.1))
            vals=[]
            for k,(v,params) in enumerate(((av,a),(bv,b))):
                mu=(v@ref['ratio_top'][j])/(v@ref['ratio_bottom'][j]) if is_ratio else v@ref['X'][j]
                sd=params[r.noise_id] if mode=='hierarchical' and (label!='balance' or case=='aluminium') else sd0
                rng=np.random.default_rng(np.random.SeedSequence([seed,k,{'stock':0,'flow':1,'balance':2,'ratio':3}[label],int(j)]))
                if label=='flow': rep=truncnorm.rvs(-mu/sd,np.inf,loc=mu,scale=sd,random_state=rng)
                else: rep=rng.normal(mu,sd)
                lo,hi=np.quantile(rep,[.025,.975]); vals.append(dict(pp_mean=float(np.mean(rep)),pp_sd=float(np.std(rep,ddof=1)),pp_q025=float(lo),pp_q975=float(hi),p_rep_ge_observed=float(np.mean(rep>=y)),residual_rmse=float(np.sqrt(np.mean((mu-y)**2)))))
            rows.append(dict(id=r.id,kind=label,observed=y,**{'reference_'+k:v for k,v in vals[0].items()},**{'studio_'+k:v for k,v in vals[1].items()}))
    return rows


def sampler_diagnostics(trace,max_depth):
    s=trace.sample_stats
    energy=np.asarray(s['energy'].transpose('chain','draw'))
    bfmi=[]
    for e in energy:
        v=float(np.var(e,ddof=1)); q=float(np.mean(np.diff(e)**2)/v) if v>0 else None
        bfmi.append(q if q is not None and math.isfinite(q) else None)
    return dict(divergences=int(s['diverging'].sum()),max_treedepth_hits=int((s['tree_depth']>=max_depth).sum()),bfmi=bfmi,chains=int(s.sizes['chain']),draws=int(s.sizes['draw']))


def posterior_run(case,project,ref,mode,ratios,args,out):
    import pymc as pm
    import arviz as az
    plan=compile_model(project,include_disabled_ratios=True)
    old,blocks=reference_graph(case,ref,mode,ratios)
    new=build_pymc_model(project)
    cfg=SamplingConfig('d06',backend_version=pm.__version__,seed=args.seed+1,chains=args.chains,draws_per_chain=args.draws,tune_per_chain=args.tune,cores=args.cores,target_accept=args.target_accept,max_treedepth=args.max_treedepth)
    # Independent seeds; both runs use explicit NUTS with the same numerical settings.
    t0=time.monotonic()
    with old:
        step=pm.NUTS(target_accept=cfg.target_accept,max_treedepth=cfg.max_treedepth)
        legacy=pm.sample(draws=cfg.draws_per_chain,tune=cfg.tune_per_chain,chains=cfg.chains,cores=cfg.cores,random_seed=args.seed,step=step,return_inferencedata=True,progressbar=not args.no_progress)
    legacy.to_netcdf(out/'reference.nc')
    old_time=time.monotonic()-t0; t0=time.monotonic()
    studio=sample_model(new,cfg,progressbar=not args.no_progress)
    studio.to_netcdf(out/'studio.nc'); new_time=time.monotonic()-t0
    a,b=arrays(legacy,plan,blocks),arrays(studio,plan)
    if any(v.shape!=(cfg.chains,cfg.draws_per_chain) for v in [*a.values(),*b.values()]): raise AssertionError('Unexpected posterior sample dimensions.')
    rows=compare_summary(a,b,margin=args.margin)
    with (out/'posterior_comparison.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # Conditional locations, not posterior predictive draws. Compute independently.
    av=np.stack([a[i] for i in plan.variable_ids],axis=-1); bv=np.stack([b[i] for i in plan.variable_ids],axis=-1)
    ap=av@ref['X'].T; bp=bv@ref['X'].T
    ids=[r.id for r in plan.linear_rows]
    if ratios:
        ap=np.concatenate([ap,(av@ref['ratio_top'].T)/(av@ref['ratio_bottom'].T)],axis=-1)
        bp=np.concatenate([bp,(bv@ref['ratio_top'].T)/(bv@ref['ratio_bottom'].T)],axis=-1)
        ids.extend(r.id for r in plan.ratio_rows)
    raw=studio.posterior['predicted_rows'].transpose('chain','draw','row_id')
    if list(raw.coords['row_id'].values)!=ids: raise AssertionError('Predicted row IDs differ.')
    np.testing.assert_allclose(raw,bp,rtol=1e-9,atol=1e-7)
    with (out/'conditional_locations.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f); w.writerow(['id','reference_mean','studio_mean','reference_sd','studio_sd'])
        for j,i in enumerate(ids): w.writerow([i,ap[...,j].mean(),bp[...,j].mean(),ap[...,j].std(ddof=1),bp[...,j].std(ddof=1)])
    ppc=predictive_report(ref,plan,av,bv,a,b,case,mode,ratios,args.seed)
    with (out/'predictive_comparison.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(ppc[0])); w.writeheader(); w.writerows(ppc)
    d1=sampler_diagnostics(legacy,cfg.max_treedepth); d2=sampler_diagnostics(studio,cfg.max_treedepth)
    counts={k:sum(r['verdict']==k for r in rows) for k in sorted({r['verdict'] for r in rows})}
    return dict(case=case,noise=mode,ratios=ratios,reference_seconds=old_time,studio_seconds=new_time,reference_diagnostics=d1,studio_diagnostics=d2,mean_screen=counts,margin_pooled_sd=args.margin,status='review_required',note='Mean screen only; review HDI/SD, diagnostics and descriptive PPC. No automatic posterior equivalence claim.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--aluminium-dir',type=Path); p.add_argument('--wood-workbook',type=Path)
    p.add_argument('--audit-dir',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--case',choices=['aluminium','wood','both'],default='both')
    p.add_argument('--stage',choices=['graph','posterior'],default='graph')
    p.add_argument('--mode',choices=['fixed','hierarchical','all'],default='all')
    p.add_argument('--ratios',choices=['on','off','default','all'],default='all')
    p.add_argument('--points',type=int,default=5); p.add_argument('--seed',type=int,default=123456)
    p.add_argument('--chains',type=int,default=4); p.add_argument('--draws',type=int,default=2000); p.add_argument('--tune',type=int,default=2000); p.add_argument('--cores',type=int,default=2)
    p.add_argument('--target-accept',type=float,default=.95); p.add_argument('--max-treedepth',type=int,default=12); p.add_argument('--margin',type=float,default=.1); p.add_argument('--no-progress',action='store_true')
    args=p.parse_args()
    if args.points<1 or args.chains<2 or args.draws<4 or args.tune<0 or not 1<=args.cores<=args.chains or not 0<args.target_accept<1 or args.max_treedepth<1 or not 0<args.margin or not math.isfinite(args.margin) or not 0<=args.seed<2**32-1: p.error('Invalid numerical settings.')
    cases=['aluminium','wood'] if args.case=='both' else [args.case]
    if 'aluminium' in cases and args.aluminium_dir is None: p.error('--aluminium-dir required')
    if 'wood' in cases and args.wood_workbook is None: p.error('--wood-workbook required')
    if args.stage=='posterior' and (args.mode=='all' or args.ratios=='all' or len(cases)>1): p.error('Posterior runs require one case, one mode and one ratio setting.')
    import pymc as pm
    import arviz as az
    import pytensor
    import scipy
    if any((parent/'.git').exists() for parent in (args.output.resolve(),*args.output.resolve().parents)):
        p.error('Use a private output directory outside the Git working tree.')
    args.output.mkdir(parents=True,exist_ok=False)
    inputs={}
    for case in cases:
        files=[args.audit_dir/case/'reference_arrays.npz',args.audit_dir/case/'likelihood_parameters.csv']
        files+= sorted(args.aluminium_dir.glob('aluminium*.txt')) if case=='aluminium' else [args.wood_workbook]
        inputs[case]={str(f):sha256(f) for f in files}
    manifest=dict(stage=args.stage,status='running',settings=vars(args),inputs=inputs,versions=dict(python=platform.python_version(),pymc=pm.__version__,arviz=az.__version__,numpy=np.__version__,pytensor=pytensor.__version__,scipy=scipy.__version__),code_hashes={name:sha256(Path(__file__).parent/name) for name in ('equivalence.py','compiler.py','legacy_import.py','pymc_backend.py','profiles.py','schema.py','validation.py','logp_check.py','reference_check.py')},results=[])
    manifest['settings']={k:str(v) if isinstance(v,Path) else v for k,v in manifest['settings'].items()}
    write_json(args.output/'manifest.json',manifest)
    try:
        for case in cases:
            ref,records=load_reference(args.audit_dir/case)
            modes=['fixed','hierarchical'] if args.mode=='all' else [args.mode]
            switches=[False,True] if args.ratios=='all' else [case=='wood' if args.ratios=='default' else args.ratios=='on']
            for mode in modes:
                for ratios in switches:
                    loader=import_aluminium if case=='aluminium' else import_wood
                    project=loader(args.aluminium_dir if case=='aluminium' else args.wood_workbook,model_unit='legacy_model_unit',noise_mode=mode,ratios_enabled=ratios)
                    compare(project,args.audit_dir/case/'reference_arrays.npz')
                    result=graph_check(case,project,ref,records,mode,ratios,args.points)
                    print('GRAPH PASS',result,flush=True); manifest['results'].append(result); write_json(args.output/'manifest.json',manifest)
                    if args.stage=='posterior':
                        result=posterior_run(case,project,ref,mode,ratios,args,args.output)
                        manifest['results'].append(result); print('POSTERIOR REVIEW',result,flush=True)
        manifest['status']='graph_passed' if args.stage=='graph' else 'posterior_review_required'
    except BaseException as exc:
        manifest['status']='failed'; manifest['error']=f'{type(exc).__name__}: {exc}'; raise
    finally: write_json(args.output/'manifest.json',manifest)

if __name__=='__main__': main()
