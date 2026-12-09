"""D05B numerical reference replay (private data supplied locally).

Compare a backend-neutral log density with independently read D01/D02 arrays,
then (unless --numeric-only) check PyMC's physical-coordinate factor densities.
No MCMC is run. The archive is never included in the public patch.
"""
import argparse
import csv
from pathlib import Path
from math import isclose, log, pi
from .compiler import compile_model
from .legacy_import import import_aluminium, import_wood
from .schema import NoiseDistribution


def _normal(x, mu, sd):
    return -.5*((x-mu)/sd)**2 - log(sd) - .5*log(2*pi)


def _trunc(x, mu, sd, lo=0., hi=None):
    from scipy.special import log_ndtr
    from scipy.stats import truncnorm
    if x < lo or (hi is not None and x > hi): return -float('inf')
    if hi is None:
        return _normal(x,mu,sd) - float(log_ndtr((mu-lo)/sd))
    # Stable two-sided normalisation, including extreme tails.
    return float(truncnorm.logpdf(x,(lo-mu)/sd,(hi-mu)/sd,loc=mu,scale=sd))


def _ig(x, alpha, beta):
    from math import lgamma
    if x<=0: return -float('inf')
    return alpha*log(beta)-lgamma(alpha)-(alpha+1)*log(x)-beta/x


def plan_logp(plan, values, random_sd):
    """Physical-coordinate log density by factor, independent of PyMC."""
    out={}
    vec=[values[i] for i in plan.variable_ids]
    noises={n.id:n for n in plan.noises}
    used={r.noise_id for r in plan.enabled_rows}
    expected={i for i in used if noises[i].distribution==NoiseDistribution.INVERSE_GAMMA}
    if set(values)!=set(plan.variable_ids) or set(random_sd)!=expected:
        raise ValueError('Unexpected variable or random SD IDs.')
    for p in plan.priors:
        x=values[p.variable_id]
        if p.distribution=='normal': lp=_normal(x,p.location,p.scale)
        elif p.distribution=='truncated_normal': lp=_trunc(x,p.location,p.scale,p.lower_bound,p.upper_bound)
        else: raise NotImplementedError(p.distribution)
        out['prior',p.variable_id]=lp
    for i in expected:
        n=noises[i]; out['noise',i]=_ig(random_sd[i],n.alpha,n.beta)
    if any(r.denominator is not None for r in plan.enabled_rows): out['domain','ratio_domain']=0.
    for r in plan.enabled_rows:
        n=noises[r.noise_id]
        sd=n.fixed_sd if n.distribution==NoiseDistribution.FIXED else random_sd[n.id]
        if sd<=0:
            out['likelihood',r.id]=-float('inf'); continue
        try: mu=r.predict(vec)
        except ZeroDivisionError:
            out['domain','ratio_domain']=-float('inf')
            # Mirrors the PyMC placeholder *only* for invalid points.
            mu=r.numerator.evaluate(vec)
        if r.distribution=='normal': lp=_normal(r.observed,mu,sd)
        elif r.distribution=='truncated_normal': lp=_trunc(r.observed,mu,sd)
        else: raise NotImplementedError(r.distribution)
        out['likelihood',r.id]=lp
    return out


def compare_factors(actual, expected, *, atol=1e-7, rtol=1e-9):
    if actual.keys()!=expected.keys():
        raise AssertionError(f'Factor ID mismatch: {actual.keys() ^ expected.keys()}')
    worst=0.
    for key, value in expected.items():
        other=actual[key]
        if not isclose(value,other,abs_tol=atol,rel_tol=rtol):
            raise AssertionError(f'{key}: {other} != {value}')
        if value not in (float('inf'),-float('inf')):
            worst=max(worst,abs(value-other))
    return worst


def _reference_density(ref, records, case, plan, vec, random_scale, mode, ratios_enabled):
    """Use original arrays/CSV, not the new compiler's coefficient/SD values.

    IDs bridge row/column ordering only. Each reference noise factor is counted
    once by its original scope, and its physical value is mapped to the new ID.
    """
    import numpy as np
    from scipy.stats import norm, truncnorm, invgamma
    m={'aluminium':46,'wood':67}[case]
    out={}; sd_values={}; seen={}
    for j,i in enumerate(ref['active']):
        mu=ref['prior_location'][j]; sd=np.sqrt(ref['prior_variance'][j]); x=vec[j]
        lp=norm.logpdf(x,loc=mu,scale=sd) if i<m else truncnorm.logpdf(x,-mu/sd,np.inf,loc=mu,scale=sd)
        out['prior',plan.variable_ids[j]]=float(lp)
    pred=ref['X']@vec
    if ratios_enabled:
        den=ref['ratio_bottom']@vec
        if np.any(den==0): raise AssertionError('Reference audit point has a zero denominator.')
        rp=(ref['ratio_top']@vec)/den
        out['domain','ratio_domain']=0.
    for rec in records:
        is_ratio=rec['row_type']=='ratio'
        if is_ratio and not ratios_enabled: continue
        j=int(rec['matrix_row']); row=(plan.ratio_rows if is_ratio else plan.linear_rows)[j]
        mu=rp[j] if is_ratio else pred[j]
        y=ref['ratio'][j] if is_ratio else ref['y'][j]
        if mode=='hierarchical' and rec['hierarchical_sd_distribution']!='fixed':
            alpha,beta=float(rec['alpha']),float(rec['beta'])
            key=('shared_balance',) if rec['noise_scope']=='shared_balance' else (rec['row_type'],j)
            sd=beta/(alpha-1)*random_scale
            if key in seen and seen[key]!=row.noise_id:
                raise AssertionError('Reference shared SD was split.')
            if row.noise_id in sd_values and seen.get(key)!=row.noise_id:
                raise AssertionError('Distinct reference SDs were merged.')
            seen[key]=row.noise_id
            sd_values[row.noise_id]=sd
            out['noise',row.noise_id]=float(invgamma.logpdf(sd,alpha,scale=beta))
        else: sd=float(rec['fixed_sd'])
        lp=norm.logpdf(y,loc=mu,scale=sd) if rec['distribution']=='normal' else truncnorm.logpdf(y,-mu/sd,np.inf,loc=mu,scale=sd)
        out['likelihood',row.id]=float(lp)
    return out,sd_values


def run_case(case, loader, audit_dir, *, numeric_only=False):
    import numpy as np
    from .reference_check import compare
    with np.load(audit_dir/'reference_arrays.npz',allow_pickle=False) as f:
        ref={k:f[k] for k in f.files}
    with (audit_dir/'likelihood_parameters.csv').open(newline='',encoding='utf-8') as f:
        records=list(csv.DictReader(f))
    results=[]
    for mode in ('fixed','hierarchical'):
        for ratios in (False,True):
            project=loader(mode,ratios)
            full=compare(project,audit_dir/'reference_arrays.npz')
            plan=compile_model(project)
            # use full plan only for the reference row ordering (disabled ratios
            # are never evaluated); the enabled model contains identical IDs.
            if not numeric_only:
                from .pymc_backend import build_pymc_model
                evaluator=build_pymc_model(project,transformed=False).compile_physical_logp()
                sampling=build_pymc_model(project)
                sampling_logp=sampling.model.compile_logp(jacobian=False)
            count=0; worst=0.; worst_pm=0.
            for j, scale in enumerate((0.7,1.,1.4)):
                rng=np.random.default_rng(100+j)
                mu=ref['prior_location']; sd=np.sqrt(ref['prior_variance'])
                m={'aluminium':46,'wood':67}[case]
                vec=np.where(ref['active']<m,mu+rng.normal(0,.15,len(mu))*sd,
                             np.maximum(.001,np.abs(mu)+.15*sd)*rng.uniform(.6,1.4,len(mu)))
                values=dict(zip(plan.variable_ids,vec,strict=True))
                expected,noise=_reference_density(ref,records,case,full,vec,scale,mode,ratios)
                actual=plan_logp(plan,values,noise)
                worst=max(worst,compare_factors(actual,expected))
                if not numeric_only:
                    worst_pm=max(worst_pm,compare_factors(evaluator(values,noise),expected))
                    total=float(sampling_logp(sampling.sampling_point(values,noise)))
                    expected_total=sum(expected.values())
                    if not isclose(total,expected_total,abs_tol=1e-6,rel_tol=1e-9):
                        raise AssertionError(f'Sampling graph log density differs: {total} != {expected_total}')
                count+=len(expected)
            result={'case':case,'noise':mode,'ratios':ratios,'points':3,'factor_comparisons':count,'max_abs_error':worst,'pymc_max_abs_error':None if numeric_only else worst_pm}
            print('PASS',result); results.append(result)
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--aluminium-dir',type=Path,required=True)
    p.add_argument('--wood-workbook',type=Path,required=True)
    p.add_argument('--audit-dir',type=Path,required=True)
    p.add_argument('--aluminium-unit',required=True)
    p.add_argument('--wood-unit',required=True)
    p.add_argument('--numeric-only',action='store_true',help='Skip PyMC graph checks; not full D05B acceptance.')
    a=p.parse_args()
    loaders={'aluminium':lambda mode,r:import_aluminium(a.aluminium_dir,model_unit=a.aluminium_unit,noise_mode=mode,ratios_enabled=r),
             'wood':lambda mode,r:import_wood(a.wood_workbook,model_unit=a.wood_unit,noise_mode=mode,ratios_enabled=r)}
    results=[]
    for case,loader in loaders.items(): results.extend(run_case(case,loader,a.audit_dir/case,numeric_only=a.numeric_only))
    print(f'PASS: {len(results)} configurations, {sum(r["points"] for r in results)} points, {sum(r["factor_comparisons"] for r in results)} factor comparisons; PyMC checked: {not a.numeric_only}. No sampling.')


if __name__=='__main__': main()
