"""Compact BaMFA model for a single level of processes (Wang et al., 2024)."""
import json
import math
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import os
import signal
import numpy as np
from scipy.stats import truncnorm

MAX_PROCESSES = 20
MAX_FLOWS = 60
MAX_VARIABLES = 80
MAX_ITERATIONS = 16000
TIMEOUT_SECONDS = 300


def variable(mu=10., sigma=5., observed=None, tau=None):
    return dict(mu=mu, sigma=sigma, observed=observed, tau=tau)


def process(i, name, stock=False, balance=False, balance_sd=1.):
    return dict(id=i, name=name, stock=stock, balance=balance, balance_sd=balance_sd)


def flow(a, b, **kwargs):
    return dict(source=a, target=b, **variable(**kwargs))


def starter():
    return dict(unit='t', period='One year', processes=[process(0,'Source'),process(1,'Processing')],
                flows=[flow(0,1,mu=100.,sigma=30.,observed=100.,tau=5.)], stocks={}, next_id=2)


def tutorial():
    d=starter()
    d['processes'][1].update(stock=True,balance=True)
    d['processes'] += [process(2,'Product'),process(3,'Residue')]
    d['flows'] += [flow(1,2,mu=70.,sigma=25.,observed=75.,tau=5.),flow(1,3,mu=20.,sigma=15.)]
    d['stocks']={'1':variable(0.,10.)}; d['next_id']=4
    return d


def stock_key(i): return f'S_{i}'
def flow_key(a,b): return f'U_{a},{b}'


def variables(d):
    return [(stock_key(p['id']), 'stock', d['stocks'][str(p['id'])]) for p in d['processes'] if p['stock']] + [
        (flow_key(f['source'],f['target']), 'flow',f) for f in d['flows']]


def finite(x, label, positive=False, nonnegative=False):
    if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x):
        raise ValueError(f'{label} must be a finite number.')
    if positive and (x<=0 or not 1e-100<=x<=1e100): raise ValueError(f'{label} must be positive and numerically representable; rescale your mass unit if needed.')
    if abs(x)>1e100: raise ValueError(f'{label} is too large; rescale your mass unit.')
    if nonnegative and x<0: raise ValueError(f'{label} must be non-negative.')
    return float(x)


def validate(d):
    if not isinstance(d,dict): raise ValueError('Expected a model object.')
    for key in ('unit','period'):
        if not isinstance(d[key],str) or not d[key].strip() or len(d[key])>80: raise ValueError(f'Enter a valid {key}.')
    ps,fs=d['processes'],d['flows']
    if not 2<=len(ps)<=MAX_PROCESSES: raise ValueError(f'Use 2 to {MAX_PROCESSES} processes.')
    if not 1<=len(fs)<=MAX_FLOWS: raise ValueError(f'Use 1 to {MAX_FLOWS} flows.')
    ids=[p['id'] for p in ps]
    if any(type(i) is not int or i<0 or i>1000000 for i in ids) or len(set(ids))!=len(ids): raise ValueError('Process IDs must be unique non-negative integers.')
    if type(d['next_id']) is not int or not max(ids)<d['next_id']<=1000001: raise ValueError('Invalid next process ID.')
    for p in ps:
        if not isinstance(p['name'],str) or not p['name'].strip() or len(p['name'])>80: raise ValueError('Process names must contain 1 to 80 characters.')
        if type(p['stock']) is not bool or type(p['balance']) is not bool: raise ValueError('Stock and balance options must be Boolean.')
        if p['balance']: finite(p['balance_sd'],f"P{p['id']} balance SD",positive=True)
    pairs=[]
    for f in fs:
        a,b=f['source'],f['target']
        if type(a) is not int or type(b) is not int or a not in ids or b not in ids or a==b: raise ValueError('Each flow must connect two different existing processes.')
        pairs.append((a,b))
    if len(set(pairs))!=len(pairs): raise ValueError('Use one flow per ordered process pair.')
    if set(d['stocks'])!={str(p['id']) for p in ps if p['stock']}: raise ValueError('Stock inputs must match the selected stock variables.')
    vv=variables(d)
    if len(vv)>MAX_VARIABLES: raise ValueError(f'Limit: {MAX_VARIABLES} active variables.')
    for key,kind,v in vv:
        finite(v['mu'],key+' prior location',nonnegative=kind=='flow')
        finite(v['sigma'],key+' prior SD',positive=True)
        y,t=v['observed'],v['tau']
        if (y is None)!=(t is None): raise ValueError(f'{key}: provide both observation and observation SD, or leave both blank.')
        if y is not None:
            finite(y,key+' observation',nonnegative=kind=='flow'); finite(t,key+' observation SD',positive=True)
    for p in ps:
        if p['balance'] and not p['stock'] and not any(p['id'] in pair for pair in pairs):
            raise ValueError(f"P{p['id']} has an empty mass balance row.")
    return vv


def design(d):
    vv=validate(d); keys=[v[0] for v in vv]; n=len(keys)
    index={k:i for i,k in enumerate(keys)}; rows=[]; y=[]; tau=[]; labels=[]; kinds=[]
    def add(row,target,sd,label,kind):
        rows.append(row);y.append(target);tau.append(sd);labels.append(label);kinds.append(kind)
    for k,kind,v in vv:
        if v['observed'] is not None:
            row=np.zeros(n);row[index[k]]=1
            add(row,v['observed'],v['tau'],k,kind)
    for p in d['processes']:
        if not p['balance']: continue
        i=p['id']; row=np.zeros(n)
        if p['stock']: row[index[stock_key(i)]]=1
        for f in d['flows']:
            a,b=f['source'],f['target']
            row[index[flow_key(a,b)]]=(int(a==i)-int(b==i))
        add(row,0.,p['balance_sd'],f'P{i} mass balance','balance')
    return dict(keys=keys, ns=sum(kind=='stock' for _,kind,_ in vv),
                mu=np.array([v['mu'] for _,_,v in vv]),sigma=np.array([v['sigma'] for _,_,v in vv]),
                X=np.asarray(rows,dtype=float).reshape(-1,n),Y=np.asarray(y,dtype=float),tau=np.asarray(tau,dtype=float),labels=labels,kinds=kinds)


def warnings_for(d, m):
    warnings=[]; linked={f[k] for f in d['flows'] for k in ('source','target')}
    isolated=[f"P{p['id']}" for p in d['processes'] if p['id'] not in linked]
    if isolated: warnings.append('Unconnected processes: '+', '.join(isolated)+'.')
    for p in d['processes']:
        i=p['id']; incoming=any(f['target']==i for f in d['flows']); outgoing=any(f['source']==i for f in d['flows'])
        if incoming and outgoing and not p['balance']: warnings.append(f'P{i} has inflows and outflows but no mass balance condition.')
        if p['stock'] and not p['balance']: warnings.append(f'P{i} stock is not linked to flows by a mass balance condition.')
        if p['balance'] and not p['stock'] and not (incoming and outgoing): warnings.append(f'P{i} has a balance but no stock variable and only one flow direction; the model favours zero throughput.')
    rank=int(np.linalg.matrix_rank(m['X']/m['tau'][:,None])) if len(m['Y']) else 0
    if rank<len(m['keys']): warnings.append(f'Linear data and balance matrix rank: {rank}/{len(m["keys"])}. Some directions depend on prior information.')
    return warnings


def prior_means(m):
    values=m['mu'].astype(float).copy(); ns=m['ns']; mu=values[ns:].copy(); sd=m['sigma'][ns:]
    values[ns:]=truncnorm.mean(-mu/sd,np.inf,loc=mu,scale=sd)
    return values


def hdi(samples,prob=.95):
    v=np.sort(np.asarray(samples,dtype=float)); k=int(np.floor(prob*len(v)))
    if not 0<k<len(v): raise ValueError('Insufficient samples for an HDI.')
    i=np.argmin(v[k:]-v[:-k]); return v[i],v[i+k]


def summary(samples):
    return np.column_stack([samples.mean(0),samples.std(0,ddof=1),np.array([hdi(v) for v in samples.T])])


def predictive_summary(rep,targets):
    return np.column_stack([targets,np.array([hdi(v) for v in rep.T]),(rep>=targets).mean(0)])


def validate_settings(draws,tune,chains):
    if not all(type(v) is int for v in (draws,tune,chains)) or not (10<=draws<=2000 and 10<=tune<=2000 and 1<=chains<=4) or chains*(draws+tune)>MAX_ITERATIONS:
        raise ValueError('Sampling settings exceed the prototype limits.')


def fit(d,draws=500,tune=500,chains=2,seed=2026):
    validate_settings(draws,tune,chains); m=design(d)
    if not len(m['Y']): raise ValueError('Add an observation or a mass balance condition before sampling.')
    import pymc as pm
    import arviz as az
    ns=m['ns']; nf=len(m['keys'])-ns; groups=[]; var_names=[]
    with pm.Model() as model:
        flows=pm.TruncatedNormal('flows',mu=m['mu'][ns:],sigma=m['sigma'][ns:],lower=0,shape=nf); var_names.append('flows')
        if ns:
            stocks=pm.Normal('stocks',mu=m['mu'][:ns],sigma=m['sigma'][:ns],shape=ns); var_names.insert(0,'stocks')
            theta=pm.math.concatenate([stocks,flows])
        else: theta=flows
        data=pm.Deterministic('datavars',pm.math.dot(m['X'],theta))
        for kind,name in [('stock','stockdata'),('flow','flowdata'),('balance','CoM')]:
            idx=np.flatnonzero(np.array(m['kinds'])==kind)
            if not len(idx): continue
            kwargs=dict(mu=data[idx],sigma=m['tau'][idx],observed=m['Y'][idx])
            if kind=='flow': pm.TruncatedNormal(name,lower=0,**kwargs)
            else: pm.Normal(name,**kwargs)
            groups.append((name,idx))
        trace=pm.sample(draws=draws,tune=tune,chains=chains,cores=1,target_accept=.95,random_seed=seed,return_inferencedata=True,progressbar=False)
        pm.sample_posterior_predictive(trace,var_names=[n for n,_ in groups],random_seed=seed+1,extend_inferencedata=True,progressbar=False)
    chain_samples=np.concatenate([trace.posterior[n].values for n in var_names],axis=2)
    samples=chain_samples.reshape(-1,len(m['keys']))
    rep=np.empty((len(samples),len(m['Y'])))
    for name,idx in groups: rep[:,idx]=trace.posterior_predictive[name].values.reshape(-1,len(idx))
    diagnostics=az.summary(trace,var_names=var_names,hdi_prob=.95,round_to='none')[['r_hat','ess_bulk','ess_tail']].to_numpy()
    residual=trace.posterior['datavars'].values.reshape(-1,len(m['Y']))
    np.testing.assert_allclose(residual,samples@m['X'].T,rtol=1e-9,atol=1e-7)
    if not np.isfinite(samples).all() or not np.isfinite(rep).all() or (samples[:,ns:]<0).any():
        raise RuntimeError('Sampling returned invalid quantities.')
    return dict(samples=samples,chain_samples=chain_samples,rep=rep,diagnostics=diagnostics,divergences=np.array(int(trace.sample_stats['diverging'].sum())))


def fingerprint(d): return hashlib.sha256(json.dumps(d,sort_keys=True,allow_nan=False).encode()).hexdigest()


def run_isolated(d,draws,tune,chains):
    validate_settings(draws,tune,chains); m=design(d)
    if not len(m['Y']): raise ValueError('Add an observation or a mass balance condition before sampling.')
    with tempfile.TemporaryDirectory() as tmp:
        inp=Path(tmp)/'input.json'; out=Path(tmp)/'output.npz'
        inp.write_text(json.dumps(dict(model=d,draws=draws,tune=tune,chains=chains),allow_nan=False))
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with subprocess.Popen([sys.executable,str(Path(__file__).resolve()),str(inp),str(out)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env,start_new_session=(os.name=='posix')) as p:
            try: _,stderr=p.communicate(timeout=TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired as e:
                if os.name=='posix': os.killpg(p.pid,signal.SIGKILL)
                else: p.kill()
                p.communicate()
                raise RuntimeError(f'Sampling exceeded {TIMEOUT_SECONDS} seconds. Reduce the model size or sampling settings.') from e
            if p.returncode: raise RuntimeError('Sampling failed:\n'+ '\n'.join(stderr.splitlines()[-12:]))
        with np.load(out,allow_pickle=False) as z: return {k:z[k] for k in z.files}


if __name__=='__main__':
    inp=json.loads(Path(sys.argv[1]).read_text()); np.savez_compressed(sys.argv[2],**fit(inp.pop('model'),**inp))
