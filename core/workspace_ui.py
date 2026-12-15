"""D09B interactive controls and historical result inspection."""
from uuid import uuid4
import io
import gzip
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from . import inference as inf
from .editor import save_edited_project
from .schema import SamplingConfig
from .result_view import quantity_summary
from .complete_export import complete_download, sankey_figure, interval_figure
from .results import posterior_predictive_checks

FONT_SIZES={'Compact':14,'Standard':16,'Large':18,'Extra large':20}


def display_preferences():
    size=st.selectbox('Text size',list(FONT_SIZES),index=1,key='workspace_text_size',help='Changes display only; no model or result changes.')
    px=FONT_SIZES[size]
    # Fixed allowlisted values only; rem-based Streamlit controls and prose.
    st.markdown(f'<style>html {{font-size:{px}px !important;}} [data-testid="stCaptionContainer"] {{font-size:0.875rem;}} </style>',unsafe_allow_html=True)
    st.caption('For larger tables or charts, browser zoom (⌘/+ or Ctrl/+) is also available.')
    return px


def progress_display():
    bar=st.progress(0,text='Preparing model')
    timing=st.empty()
    def report(state):
        count,total=state['completed'],state['total']
        stage=state['stage']
        fraction=1. if stage=='Complete' else min(.99,count/total)
        bar.progress(fraction,text=f'{stage} · {count}/{total} tuning and sampling iterations · {int(100*fraction)}%')
        eta=state.get('estimated_sampling_remaining')
        estimate=f'Estimated sampling remaining: ~{eta:.0f}s' if eta is not None else 'Sampling ETA not yet available' if stage in ('Preparing model','Sampling') else 'Archive verification' if stage!='Complete' else 'Verified archive ready'
        timing.caption(f"Elapsed: {state['elapsed']:.0f}s · {estimate} · Worker limit remaining: {state['remaining_limit']:.0f}s")
    return report


def inference_page(p, archive, install, px=16):
    st.subheader('Bayesian inference')
    st.caption('Sampling is optional and starts only when you press Run inference. Validation does not sample.')
    try:
        plan=inf.compile_model(p)
    except Exception as exc:
        st.error(f'Model is not ready for inference: {exc}'); return
    a,b=st.columns(2); a.metric('Latent quantities',len(plan.variable_ids)); b.metric('Enabled likelihood rows',len(plan.enabled_rows))
    limits=inf.execution_limits()
    st.caption('Execution mode: '+('Local research' if limits.research else 'Online / bounded preview'))
    if not 1<=len(plan.variable_ids)<=limits.latent or not 1<=len(plan.enabled_rows)<=limits.rows:
        st.warning(f'This mode supports up to {limits.latent} latent quantities and {limits.rows} enabled likelihood rows (at least one of each).'); return
    if limits.research:
        st.info('Local research mode: up to four workers, bounded by available CPUs. Save the project first. Memory and archive limits still apply. Short runs are exploratory, not evidence of convergence.')
    else:
        st.info('One worker; five-minute execution limit. Save the project first. Progress is based on completed sampler iterations; estimated time may change. No automatic retry. Short runs are exploratory, not evidence of convergence.')
    with st.form('inference-settings'):
        c1,c2=st.columns(2)
        chains=c1.number_input('Chains',1,limits.chains,2,step=1)
        tune=c2.number_input('Tuning iterations per chain',10,limits.iterations,250,step=10)
        draws=c1.number_input('Retained draws per chain',10,limits.iterations,250,step=10)
        target=c2.number_input('Target acceptance',.8,.99,.95,step=.01)
        cores=1; metadata={}
        if limits.research:
            cores=c1.number_input('Parallel workers',1,limits.cores,1,step=1)
            metadata={'worker_timeout_seconds':int(c2.number_input('Worker timeout (seconds)',300,limits.timeout,1800,step=300))}
            st.caption('Parallel workers must not exceed chains. Estimated retained arrays are limited to 64 MiB; this is not a guarantee of available RAM.')
        with st.expander('Advanced settings'):
            seed=st.number_input('Random seed',0,2**32-2,2026,step=1)
            depth=st.number_input('Maximum tree depth',4,12,10,step=1)
        submitted=st.form_submit_button('Run inference',type='primary')
    failed=False
    if submitted:
        config=SamplingConfig('sampling-'+uuid4().hex,chains=int(chains),draws_per_chain=int(draws),tune_per_chain=int(tune),seed=int(seed),target_accept=float(target),max_treedepth=int(depth),cores=int(cores),metadata=metadata)
        try:
            report=progress_display()
            updated=inf.run_isolated(p,config,archive,progress=report)
            install(updated.project,updated)
            p,archive=updated.project,updated
            st.session_state['last_completed_run']=p.result_manifests[-1].id
        except Exception as exc:
            failed=True
            st.error(str(exc)); st.caption('The previous project and saved runs are unchanged.')
    last=st.session_state.get('last_completed_run')
    if last and any(r.id==last for r in p.result_manifests):
        if not failed: st.success('Inference finished. Download the complete results before closing the browser.')
        else: st.info('Showing the previously completed run.')
        results_page(p,archive,px,run_id=last,immediate=True)


def _complete_controls(p,archive,rid):
    # Session-scoped cache; install() clears it whenever a project is changed.
    key=(st.session_state.get('v2_revision'),rid)
    try:
        cached=st.session_state.get('complete_export')
        if cached is None or cached[0]!=key:
            with st.spinner('Preparing complete download…'):
                cached=(key,complete_download(p,archive,rid))
            st.session_state['complete_export']=cached
        with st.container(key='complete-results',border=True):
            st.markdown('<style>.st-key-complete-results [data-testid="stDownloadButton"] button {background:#087f5b;color:white;border-color:#087f5b;font-weight:700;} .st-key-complete-results [data-testid="stDownloadButton"] button:hover {background:#066649;color:white;}</style>',unsafe_allow_html=True)
            st.download_button('⬇ Download ALL results (.zip)',cached[1],file_name=rid+'-complete.zip',mime='application/zip',type='primary',key='complete-'+rid,use_container_width=True)
            st.caption('Includes project.bamfa (all saved runs), numeric artifacts, selected-run charts and reopening instructions. Keep this ZIP before leaving the page.')
    except Exception as exc:
        st.warning(f'Complete results ZIP unavailable: {exc}')
    try:
        st.download_button('Download complete project (.bamfa)',save_edited_project(p,archive),file_name='project.bamfa',mime='application/zip',key='complete-project-'+rid)
    except Exception as exc:
        st.error(f'Project archive unavailable: {exc}')


def _download_table(label,table,key):
    st.download_button(label,table.to_csv(index=False).encode(),file_name=key+'.csv',mime='text/csv',key=key)


def results_page(p,archive,px, *, run_id=None, immediate=False):
    st.subheader('Latest results' if immediate else 'Results history')
    if not p.result_manifests:
        st.info('No saved runs. Use Inference to run a small model, or open a project containing results.'); return
    rid=run_id or st.selectbox('Inspect run',[r.id for r in reversed(p.result_manifests)],key=f'inspect-run-{p.project_id}')
    run=next(r for r in p.result_manifests if r.id==rid)
    if run.status!='current': st.warning('Historical run: model inputs have changed. These results do not describe the current model.')
    _complete_controls(p,archive,rid)
    if not immediate:
        st.dataframe(pd.DataFrame([{'Run':r.id,'Status':r.status,'Created':r.created_at,'Variables':len(r.variable_ids)} for r in p.result_manifests]),hide_index=True,use_container_width=True)
    try:
        idata,meta=inf.load_run(p,archive,rid)
        config=next(c for c in p.sampling_configs if c.id==run.sampling_config_id)
        unknown=set(config.metadata.get('unrecorded_fields',[]))
        st.caption(f'{config.chains} chains · {config.draws_per_chain} retained draws/chain · {config.tune_per_chain} tuning iterations/chain')
        if unknown: st.caption('Legacy run; settings not recorded: '+', '.join(sorted(unknown)))
        summary,diag,metrics=quantity_summary(idata,run.variable_ids,None if 'max_treedepth' in unknown else config.max_treedepth)
        theta=inf.theta_array(idata,run.variable_ids)
        st.subheader('Posterior flow network')
        snapshot=meta.get('provenance',{}).get('network')
        if not snapshot and run.status=='current': snapshot=inf.network_snapshot(p)
        if snapshot:
            fig=sankey_figure(idata,run.variable_ids,snapshot,px)
            if fig is not None:
                st.download_button('Download Sankey diagram (HTML)',fig.to_html(include_plotlyjs=True).encode(),file_name=rid+'-sankey.html',mime='text/html',key='sankey-'+rid)
                with st.expander('View interactive Sankey',expanded=immediate):
                    st.plotly_chart(fig,use_container_width=True,theme=None,config={'toImageButtonOptions':{'format':'png','filename':'posterior-sankey','scale':2}})
                st.caption('Widths represent posterior means; crossing links may remain in cyclic networks. Open the standalone HTML for more space. Stock changes and balance residuals are reported separately.')
            else: st.caption('No positive flows to display.')
        else: st.caption('Historical topology not available; current topology will not be substituted.')
        st.subheader('Posterior quantities · 95% HDI')
        st.dataframe(summary,hide_index=True,use_container_width=True)
        _download_table('Download posterior summary',summary,'posterior-summary-'+rid)
        with st.expander('Compare posterior intervals', expanded=True):
            snapshot=meta.get('provenance',{}).get('network')
            if not snapshot and run.status=='current': snapshot=inf.network_snapshot(p)
            names={x['id']:x['name'] for x in snapshot['processes']} if snapshot else {}
            interval_labels={f['id']:f"{f['id']} · {names[f['source']]} → {names[f['target']]}" for f in snapshot['flows']} if snapshot else {}
            chosen=st.multiselect('Quantities to compare (up to 25)',list(run.variable_ids),default=list(run.variable_ids[:20]),max_selections=25,format_func=lambda vid, mapping=interval_labels: mapping.get(vid,vid),key='interval-'+rid)
            if chosen:
                fig,overview=interval_figure(idata,run.variable_ids,chosen,snapshot,px)
                st.plotly_chart(fig,use_container_width=True,theme=None,config={'toImageButtonOptions':{'format':'png','filename':'posterior-intervals','scale':2}})
                st.download_button('Download interval chart (HTML)',fig.to_html(include_plotlyjs=True).encode(),file_name=rid+'-intervals.html',mime='text/html',key='interval-html-'+rid)
                _download_table('Download selected intervals',overview,'intervals-'+rid)
                st.caption('Empirical shortest 95% intervals from pooled posterior draws. Inspect convergence diagnostics before interpreting estimates.')
        selected=st.selectbox('Quantity to plot',list(run.variable_ids),key='plot-'+rid)
        values=theta.sel(variable_id=selected).values
        a,b=st.columns(2)
        hist=go.Figure(go.Histogram(x=values.reshape(-1),nbinsx=35)); hist.update_layout(title='Marginal posterior',xaxis_title=selected,yaxis_title='Count',font={'size':px})
        trace=go.Figure()
        for j,chain in enumerate(values): trace.add_scatter(y=chain,mode='lines',name=f'Chain {j+1}')
        trace.update_layout(title='Trace',xaxis_title='Retained draw',yaxis_title=selected,font={'size':px})
        a.plotly_chart(hist,use_container_width=True); b.plotly_chart(trace,use_container_width=True)
        st.subheader('Sampling diagnostics')
        st.caption('Inspect R-hat, effective sample size, MCSE, divergences and tree-depth hits together. Unavailable diagnostics are not zero; a completed run is not necessarily converged.')
        if meta.get('provenance',{}).get('origin')=='legacy-studio-v0.3':
            st.info('Migrated legacy posterior. Per-draw sampler statistics were not recorded.')
            if 'reported_divergences' in meta['provenance']: st.write('Reported historical divergences:',meta['provenance']['reported_divergences'])
        diagnostic_labels={'divergence_count':'Divergences','tree_depth_hit_count':'Maximum tree-depth hits','max_treedepth':'Tree-depth limit','bfmi_by_chain':'BFMI by chain','min_bfmi':'Minimum BFMI','max_r_hat':'Maximum R-hat','min_ess_bulk':'Minimum bulk ESS','min_ess_tail':'Minimum tail ESS'}
        st.dataframe(pd.DataFrame([{'Diagnostic':diagnostic_labels[k],'Value':'Unavailable' if v is None or v==[] else str(v)} for k,v in metrics.items()]),hide_index=True,use_container_width=True)
        st.dataframe(diag,hide_index=True,use_container_width=True); _download_table('Download diagnostics',diag,'diagnostics-'+rid)
        numeric=diag.select_dtypes(include='number').to_numpy()
        if not np.isfinite(numeric).all(): st.warning('One or more variable-level diagnostics are non-finite or unavailable. Inspect the table; do not interpret them as evidence of convergence.')
        if config.chains<2 or config.draws_per_chain<100: st.warning('Limited chains or draws: diagnostics may be unavailable or unreliable.')
        if (metrics['divergence_count'] not in (None,0) or metrics['tree_depth_hit_count'] not in (None,0) or (metrics['max_r_hat'] is not None and metrics['max_r_hat']>1.01) or (metrics['min_bfmi'] is not None and metrics['min_bfmi']<.3)): st.warning('Potential sampling problems; inspect diagnostics before using estimates.')
        st.subheader('Posterior predictive checks')
        pred=posterior_predictive_checks(idata)
        if not pred.empty:
            ids=meta.get('provenance',{}).get('observation_ids')
            if ids and len(ids)==len(pred): pred.insert(0,'observation_id',ids)
            st.caption('95% equal-tail predictive intervals from simulated observations, not conditional likelihood locations.')
            st.dataframe(pred,hide_index=True,use_container_width=True); _download_table('Download predictive checks',pred,'predictive-'+rid)
        else: st.caption('Predictive samples unavailable for this run.')
        st.subheader('Mass balance residuals')
        residual=archive.result_files.get(f'results/{rid}/mass-balance-residuals.csv')
        if residual:
            table=pd.read_csv(io.BytesIO(residual))
            if not table.empty:
                st.caption('Posterior balance expression minus its target; 95% equal-tail intervals.')
                st.dataframe(table,hide_index=True,use_container_width=True); _download_table('Download residuals',table,'residuals-'+rid)
            else: st.caption('No enabled mass balance rows in this run.')
        else: st.caption('Separate posterior balance residuals were not stored in this run.')
        st.subheader('Downloads')
        raw=archive.result_files.get(f'results/{rid}/posterior.npz')
        if raw is not None:
            st.download_button('Download numeric posterior bundle',raw,file_name=rid+'-posterior.npz',mime='application/octet-stream')
            st.download_button('Download bundle metadata',archive.result_files[f'results/{rid}/metadata.json'],file_name=rid+'-metadata.json',mime='application/json')
        with st.expander('Export selected quantity draws'):
            frame=pd.DataFrame({'chain':np.repeat(np.arange(1,values.shape[0]+1),values.shape[1]),'draw':np.tile(np.arange(1,values.shape[1]+1),values.shape[0]),'variable_id':selected,'value':values.reshape(-1)})
            _download_table('Download selected draws',frame,'draws-'+rid)
        with st.expander('Export all posterior quantities'):
            if theta.size>2_000_000:
                st.caption('Large run: use the numeric bundle or complete project download instead.')
            elif st.button('Prepare all posterior draws (CSV.gz)',key='all-draws-'+rid):
                array=theta.values
                frame=pd.DataFrame(array.reshape(-1,array.shape[2]),columns=list(run.variable_ids))
                frame.insert(0,'draw',np.tile(np.arange(1,array.shape[1]+1),array.shape[0]))
                frame.insert(0,'chain',np.repeat(np.arange(1,array.shape[0]+1),array.shape[1]))
                st.download_button('Download all posterior draws',gzip.compress(frame.to_csv(index=False).encode()),file_name=rid+'-draws.csv.gz',mime='application/gzip')
        st.caption('To preserve all runs and their original metadata together, download the complete .bamfa project from Project.')
    except Exception as exc: st.error(f'Cannot inspect this result: {exc}')
