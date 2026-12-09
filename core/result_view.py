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
