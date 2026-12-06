"""Numerical and structural checks; optional 10-draw sampling test."""
import argparse
import copy
import numpy as np
from scipy.special import ndtr
from model import (starter,tutorial,design,process,flow,variable,prior_means,validate_settings,run_isolated,hdi,MAX_PROCESSES,MAX_FLOWS)
from visualisation import dot_graph,sankey


def reference(d,n=20000):
    m=design(d); X,Y,tau=m['X'],m['Y'],m['tau']; ns=m['ns']
    precision=np.diag(1/m['sigma']**2)+X.T@(X/tau[:,None]**2)
    cov=np.linalg.solve(precision,np.eye(len(m['keys']))); loc=cov@(m['mu']/m['sigma']**2+X.T@(Y/tau**2))
    rng=np.random.default_rng(2026); batches=[]; total=0; idx=np.flatnonzero(np.array(m['kinds'])=='flow')
    for _ in range(100):
        p=rng.multivariate_normal(loc,cov,size=30000); p=p[(p[:,ns:]>=0).all(1)]
        weight=np.prod(.5/ndtr((p@X[idx].T)/tau[idx]),axis=1)
        p=p[rng.random(len(p))<weight]; batches.append(p); total+=len(p)
        if total>=n: return np.concatenate(batches)[:n]
    raise RuntimeError('Insufficient reference samples.')


def bad(d):
    try: design(d)
    except ValueError: return
    raise AssertionError('Invalid model accepted')


def main(smoke=False):
    d=tutorial(); m=design(d)
    np.testing.assert_array_equal(m['X'],[[0,1,0,0],[0,0,1,0],[1,-1,1,1]])
    np.testing.assert_array_equal(m['Y'],[100,75,0]); np.testing.assert_array_equal(m['tau'],[5,5,1]); assert m['keys']==['S_1','U_0,1','U_1,2','U_1,3']
    s=reference(d); np.testing.assert_allclose(s.mean(0),[1.28,99.68,75.10,23.28],atol=.35,rtol=0)
    e=tutorial(); e['stocks']['1'].update(observed=5.,tau=3.); assert np.diff(hdi(reference(e)[:,3]))[0]<np.diff(hdi(s[:,3]))[0]
    a=starter(); assert design(a)['X'].shape==(1,1); assert design(a)['ns']==0
    # A new internal process, recycle flow and noncontiguous IDs.
    n=tutorial(); n['processes'].append(process(9,'Recycling',stock=True,balance=True)); n['next_id']=10
    n['stocks']['9']=variable(-2.,5.); n['flows'] += [flow(3,9),flow(9,1)]; mm=design(n)
    assert mm['keys']==['S_1','S_9','U_0,1','U_1,2','U_1,3','U_3,9','U_9,1']
    np.testing.assert_array_equal(mm['X'][-2:],[[1,0,-1,1,1,0,-1],[0,1,0,0,0,-1,1]])
    assert 'p9 -> p1' in dot_graph(n)
    fig=sankey(n,mm,prior_means(mm),'Prior'); link=fig.data[0].link
    assert tuple(link.source)==(0,1,1,3,4) and tuple(link.target)==(1,2,3,4,1)
    assert len(link.value)==5 and min(link.value)>=0
    # Zero flow observations are legitimate; unknown is None.
    z=starter(); z['flows'][0]['observed']=0.; assert design(z)['Y'][0]==0
    z['flows'][0]['observed']=None; z['flows'][0]['tau']=None; assert design(z)['X'].shape==(0,1)
    for k,v in [('sigma',0),('observed',-1),('tau',None),('mu',float('inf'))]:
        x=starter(); x['flows'][0][k]=v; bad(x)
    x=tutorial(); x['flows'].append(copy.deepcopy(x['flows'][0])); bad(x)
    x=tutorial(); x['flows'][0]['target']=0; bad(x)
    x=tutorial(); x['flows'][0]['target']=99; bad(x)
    x=tutorial(); x['processes'][1]['balance_sd']=0; bad(x)
    x=tutorial(); x['processes'] += [process(i,str(i)) for i in range(4,MAX_PROCESSES+1)]; x['next_id']=MAX_PROCESSES+1; bad(x)
    x=starter(); x['processes']=[process(i,str(i)) for i in range(10)]; x['next_id']=10; x['flows']=[flow(i,j) for i in range(10) for j in range(10) if i!=j][:MAX_FLOWS+1]; bad(x)
    try: validate_settings(2001,500,2)
    except ValueError: pass
    else: raise AssertionError('Sampling limit not enforced')
    print('Structural, input, Sankey, and numerical reference checks passed.')
    print('Tutorial posterior reference means:',np.round(s.mean(0),2))
    if smoke:
        for config in (a,d,n):
            result=run_isolated(config,10,10,1); model=design(config)
            assert result['samples'].shape==(10,len(model['keys']))
            assert result['rep'].shape==(10,len(model['Y']))
            assert np.isfinite(result['samples']).all() and np.isfinite(result['rep']).all()
            assert (result['samples'][:,model['ns']:]>=0).all()
        print('Sampling smoke tests passed (1 chain, 10 tune, 10 draws per model).')

def ui_check():
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    app=AppTest.from_file(str(Path(__file__).with_name('app.py'))).run(timeout=30)
    assert not app.exception, [str(e) for e in app.exception]
    next(b for b in app.button if b.label=='Load tutorial').click().run(timeout=30)
    assert not app.exception, [str(e) for e in app.exception]
    assert len(app.session_state['base']['processes'])==4
    next(b for b in app.button if b.label=='Add process').click().run(timeout=30)
    assert not app.exception, [str(e) for e in app.exception]
    assert len(app.session_state['base']['processes'])==5
    next(b for b in app.button if b.label=='New system').click().run(timeout=30)
    assert not app.exception, [str(e) for e in app.exception]
    assert len(app.session_state['base']['processes'])==2
    print('Interface startup and system editor checks passed.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--smoke',action='store_true'); parser.add_argument('--ui',action='store_true'); args=parser.parse_args(); main(args.smoke)
    if args.ui: ui_check()
