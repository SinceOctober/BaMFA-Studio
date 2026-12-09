"""Numerical and structural checks; optional 10-draw sampling test."""
import argparse
import copy
import gzip
import numpy as np
from scipy.special import ndtr
from model import (starter,tutorial,design,process,flow,variable,prior_means,validate_settings,run_isolated,hdi,fingerprint,MAX_PROCESSES,MAX_FLOWS)
from visualisation import dot_graph,sankey
from project_io import build_project_archive, load_project_archive, load_project_file, safe_filename, predictive_draws_csv_gz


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

    # Versioned project archive round-trip, with and without saved results.
    model_only = build_project_archive(d, 'First BaMFA model', None)
    loaded_model, loaded_meta = load_project_archive(model_only)
    assert fingerprint(loaded_model) == fingerprint(d)
    assert loaded_meta['results_included'] is False and loaded_meta['result'] is None
    legacy_model, legacy_meta = load_project_file(__import__('json').dumps(d).encode(), 'legacy-model.json')
    assert fingerprint(legacy_model) == fingerprint(d) and legacy_meta['app_version'] == '0.2.0'

    fake_chains = s[:20].reshape(2,10,-1)
    fake_rep = np.tile(m['Y'], (20,1))
    fake_result = {'fingerprint':fingerprint(d), 'settings':(2,10,10), 'res':{
        'samples':fake_chains.reshape(-1,fake_chains.shape[-1]),
        'chain_samples':fake_chains, 'rep':fake_rep,
        'diagnostics':np.ones((len(m['keys']),3)), 'divergences':np.array(0)}}
    with_results = build_project_archive(d, 'First BaMFA model', fake_result)
    loaded_model, loaded_meta = load_project_archive(with_results)
    assert loaded_meta['results_included'] is True
    restored = loaded_meta['result']
    np.testing.assert_allclose(restored['res']['samples'], fake_result['res']['samples'])
    np.testing.assert_allclose(restored['res']['rep'], fake_result['res']['rep'])
    assert restored['settings'] == (2,10,10)
    assert safe_filename('First BaMFA model') == 'First-BaMFA-model.bamfa'
    with gzip.GzipFile(fileobj=__import__('io').BytesIO(predictive_draws_csv_gz(d, restored))) as stream:
        assert b'chain,draw' in stream.read()[:100]
    stale = dict(fake_result, fingerprint='not-the-current-model')
    stale_archive = build_project_archive(d, 'Stale result test', stale)
    _, stale_meta = load_project_archive(stale_archive)
    assert stale_meta['results_included'] is False
    example_path = __import__('pathlib').Path(__file__).with_name('examples') / 'First-BaMFA-model.bamfa'
    if example_path.exists():
        example_model, example_meta = load_project_file(example_path.read_bytes(), example_path.name)
        assert len(example_model['processes']) == 4 and not example_meta['results_included']

    print('Structural, input, Sankey, numerical reference, and project persistence checks passed.')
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
    app=AppTest.from_file(str(Path(__file__).with_name('legacy_app.py'))).run(timeout=30)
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
    print('Legacy interface startup and system editor checks passed.')
    native=AppTest.from_file(str(Path(__file__).with_name('app.py'))).run(timeout=30)
    assert not native.exception, [str(e) for e in native.exception]
    assert len(native.session_state['v2_project'].processes)==2
    native.radio(key='workspace_page').set_value('Validation').run(timeout=30)
    next(b for b in native.button if b.label=='Validate for inference').click().run(timeout=30)
    assert not native.exception, [str(e) for e in native.exception]
    assert native.session_state['v2_validation'][1] is not None
    print('Native interface startup and deterministic validation passed.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--smoke',action='store_true'); parser.add_argument('--ui',action='store_true'); args=parser.parse_args(); main(args.smoke)
    if args.ui: ui_check()
