"""Explicit one-at-a-time prior comparison; independent project files."""
from dataclasses import replace
from uuid import uuid4
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import inference as inf
from .editor import save_edited_project
from .fingerprint import model_fingerprint
from .prior_comparison import DEFAULT_FACTORS, MAX_COMPARISON_BYTES, scenario_models, verified_record, comparison_tables, comparison_zip
from .schema import SamplingConfig
from .workspace_ui import progress_display


def prior_comparison_page(p):
    st.subheader('Prior comparison')
    st.caption('Compare up to five prior SD settings. Observations, likelihoods, balances and prior locations are unchanged. Each scenario is an independent project. No automatic sampling.')
    limits=inf.execution_limits()
    state=st.session_state.get('prior_comparison')
    if state is None:
        with st.form('comparison-create'):
            n=st.number_input('Number of scenarios',1,5,3,step=1)
            st.caption('P1 is the baseline (1×). Only the first selected number of factors is used.')
            factors=[1.]+[float(st.number_input(f'P{i+1} SD multiplier',.1,10.,DEFAULT_FACTORS[i],step=.05)) for i in range(1,5)]
            a,b=st.columns(2)
            chains=a.number_input('Comparison chains',1,limits.chains,2,step=1)
            tune=b.number_input('Comparison tuning per chain',10,limits.iterations,250,step=10)
            draws=a.number_input('Comparison draws per chain',10,limits.iterations,250,step=10)
            target=b.number_input('Comparison target acceptance',.8,.99,.95,step=.01)
            seed=a.number_input('Comparison seed',0,2**32-2,2026,step=1)
            depth=b.number_input('Comparison maximum tree depth',4,12,10,step=1)
            cores=1; metadata={}
            if limits.research:
                cores=a.number_input('Comparison workers',1,limits.cores,1,step=1)
                metadata={'worker_timeout_seconds':int(b.number_input('Comparison timeout (seconds)',300,limits.timeout,1800,step=300))}
            create=st.form_submit_button('Create comparison',type='primary')
        if create:
            try:
                base=replace(p,result_manifests=(),sampling_configs=())
                factors=tuple(factors[:int(n)])
                models=scenario_models(base,factors)
                cfg=SamplingConfig('comparison-'+uuid4().hex,chains=int(chains),tune_per_chain=int(tune),draws_per_chain=int(draws),target_accept=float(target),seed=int(seed),max_treedepth=int(depth),cores=int(cores),metadata=metadata)
                for q in models.values(): inf.check_run(q,cfg)
                st.session_state['prior_comparison']={'base':base,'factors':factors,'config':cfg,'models':models,'records':{},'id':uuid4().hex}
                st.rerun()
            except Exception as exc: st.error(str(exc))
        return
    base, factors, cfg, models, records=(state[k] for k in ('base','factors','config','models','records'))
    key=state['id']
    if model_fingerprint(base)!=model_fingerprint(p):
        st.warning('The workspace model has changed. This comparison remains tied to its saved baseline, not the current workspace.')
    st.caption(f'Frozen baseline: {base.name} · {model_fingerprint(base)[:12]} · {cfg.chains} chains, {cfg.draws_per_chain} draws/chain')
    st.dataframe(pd.DataFrame([{'Scenario':k,'Prior SD multiplier':f,'Status':'Completed' if k in records else 'Not run'} for k,f in zip(models,factors)]),hide_index=True,use_container_width=True)
    label=st.selectbox('Scenario',list(models),key='comparison-scenario-'+key)
    q=models[label]
    st.download_button('Download scenario model (.bamfa)',save_edited_project(q),file_name=label+'-model.bamfa',key='comparison-model-'+key)
    pending=state.get('pending')
    if pending is not None:
        st.warning('A completed scenario exceeds the comparison storage limit. Save it separately before clearing this temporary result.')
        st.download_button('Download completed scenario now',pending[1],file_name=pending[0]+'.bamfa',key='comparison-pending-'+key)
        if st.button('I have saved the temporary result',key='comparison-pending-clear-'+key):
            state.pop('pending',None); st.rerun()
    if label in records:
        st.download_button('Download completed scenario (.bamfa)',records[label]['payload'],file_name=label+'.bamfa',key='comparison-run-file-'+key)
        st.caption('Completed scenario retained. Start a new comparison to repeat with different settings.')
    elif pending is None:
        if st.button('Run selected scenario',type='primary',key='comparison-run-'+key):
            try:
                updated=inf.run_isolated(q,replace(cfg,id='sampling-'+uuid4().hex),None,progress=progress_display())
                payload=save_edited_project(updated.project,updated)
                record=verified_record(q,cfg,payload)
                if sum(len(r['payload']) for r in records.values())+len(payload)>MAX_COMPARISON_BYTES:
                    st.warning('Comparison storage limit reached. Download this completed scenario now; it has not been added to the comparison.')
                    state['pending']=(label,payload)
                    st.download_button('Download completed scenario now',payload,file_name=label+'.bamfa',key='comparison-overflow-'+key)
                else:
                    records[label]=record
                    st.session_state.pop('prior_comparison_zip',None)
                    st.success(f'{label} completed. The workspace model and other runs are unchanged.')
                    st.download_button('Download completed scenario (.bamfa)',payload,file_name=label+'.bamfa',key='comparison-just-completed-'+key)
            except Exception as exc: st.error(f'Scenario failed: {exc}')
        with st.expander('Restore a previously completed scenario'):
            upload=st.file_uploader('Completed scenario .bamfa',type=['bamfa'],key='comparison-upload-'+key+'-'+label)
            if st.button('Import completed scenario',key='comparison-import-'+key):
                try:
                    if upload is None: raise ValueError('Select a scenario file.')
                    if sum(len(r['payload']) for r in records.values())+upload.size>MAX_COMPARISON_BYTES: raise ValueError('Comparison storage limit exceeded.')
                    records[label]=verified_record(q,cfg,upload.getvalue())
                    st.session_state.pop('prior_comparison_zip',None)
                    st.success(f'{label} restored.')
                    st.rerun()
                except Exception as exc: st.error(str(exc))
    if records:
        intervals,diagnostics,residuals=comparison_tables(records)
        st.subheader('Posterior comparison · 95% HDI')
        vid=st.selectbox('Quantity',list(intervals.variable_id.unique()),key='comparison-quantity-'+key)
        selected=intervals[intervals.variable_id==vid]
        fig=go.Figure()
        for r in selected.itertuples(index=False):
            fig.add_scatter(x=[r.lower,r.upper],y=[r.scenario,r.scenario],mode='lines',line={'width':3},showlegend=False)
            fig.add_scatter(x=[r.mean],y=[r.scenario],mode='markers',marker={'size':9},showlegend=False)
        fig.update_layout(template='plotly_white',xaxis_title=f'{base.unit_system} / {base.period}',height=320)
        st.plotly_chart(fig,use_container_width=True,theme=None)
        st.dataframe(selected,hide_index=True,use_container_width=True)
        st.caption('Intervals are empirical shortest 95% intervals. Check diagnostics; separate runs use the same configured seed and are not evidence of convergence.')
        st.dataframe(diagnostics,hide_index=True,use_container_width=True)
        if not residuals.empty: st.dataframe(residuals,hide_index=True,use_container_width=True)
        st.download_button('Download all comparison intervals (CSV)',intervals.to_csv(index=False).encode(),file_name='comparison-intervals.csv',key='comparison-csv-'+key)
    # Explicit preparation to avoid repeatedly constructing a large ZIP on reruns.
    if st.button('Prepare complete comparison ZIP',key='comparison-prepare-'+key):
        try: st.session_state['prior_comparison_zip']=(key,tuple((k,r['run_id']) for k,r in records.items()),comparison_zip(base,factors,cfg,records))
        except Exception as exc: st.error(str(exc))
    cached=st.session_state.get('prior_comparison_zip')
    if cached and cached[:2]==(key,tuple((k,r['run_id']) for k,r in records.items())):
        st.download_button('Download complete comparison (.zip)',cached[2],file_name='prior-comparison.zip',type='primary',key='comparison-download-'+key)
    st.caption('Download the comparison before closing the browser. The baseline and each completed scenario can be reopened independently.')
    if st.checkbox('I have saved this comparison and want to clear it',key='comparison-clear-confirm-'+key):
        if st.button('Clear comparison',key='comparison-clear-'+key):
            st.session_state.pop('prior_comparison',None); st.session_state.pop('prior_comparison_zip',None); st.rerun()
