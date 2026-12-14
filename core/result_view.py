"""Read-only views of verified posterior runs; never sample or use stale model topology."""
import numpy as np
import pandas as pd
from .inference import theta_array
from .results._compat import group_dataset, group_names, build_inference_data
from .results import posterior_summary, diagnostic_summary


def quantity_summary(idata, ids, max_treedepth=None):
    theta=theta_array(idata,ids)
    groups={'posterior':theta.to_dataset(name='theta')}
    if 'sample_stats' in group_names(idata): groups['sample_stats']=group_dataset(idata,'sample_stats')
    subset=build_inference_data(groups)
    table=posterior_summary(subset)
    diag,metrics=diagnostic_summary(subset,max_treedepth=max_treedepth)
    return table,diag,metrics


def network_links(idata, ids, snapshot):
    if not snapshot: return [],[],[]
    theta=theta_array(idata,ids).values
    means=dict(zip(ids,theta.mean(axis=(0,1)),strict=True))
    nodes=snapshot['processes']; ix={p['id']:i for i,p in enumerate(nodes)}
    links=[]
    for f in snapshot['flows']:
        value=means.get(f['id'],f['fixed'])
        if value is None or not np.isfinite(value) or value<0: raise ValueError('Invalid flow in run network snapshot.')
        if value>0:
            links.append((ix[f['source']],ix[f['target']],float(value),f['id']))
    return [p['name'] for p in nodes],links,[p['id'] for p in nodes]


def interval_overview(idata, ids, selected, probability=.95):
    """Empirical shortest posterior intervals; no current-project assumptions.

    For skewed posteriors the mean may be outside the shortest interval.
    Draws are pooled across chains; diagnostics must be inspected separately.
    """
    ids=tuple(ids); selected=tuple(selected)
    if not 0 < probability < 1 or not selected or len(set(selected))!=len(selected) or not set(selected)<=set(ids):
        raise ValueError('Select unique saved quantities and a valid interval probability.')
    theta=theta_array(idata,ids)
    result=[]
    for vid in selected:
        values=theta.sel(variable_id=vid).values.reshape(-1)
        ordered=np.sort(values); count=len(ordered)
        step=int(np.floor(probability*count))
        if not 0 < step < count:
            raise ValueError('Too few posterior draws for an empirical interval.')
        start=int(np.argmin(ordered[step:]-ordered[:-step]))
        result.append({'variable_id':vid,'mean':float(values.mean()),'lower':float(ordered[start]),'upper':float(ordered[start+step])})
    return pd.DataFrame(result)
