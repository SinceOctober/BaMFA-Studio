import copy
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy.stats import norm, truncnorm
from model import (starter,tutorial,process,flow,variable,stock_key,flow_key,variables,design,
                   warnings_for,prior_means,summary,predictive_summary,fingerprint,run_isolated,
                   MAX_PROCESSES,MAX_FLOWS,MAX_VARIABLES,TIMEOUT_SECONDS)
from visualisation import dot_graph,sankey

st.set_page_config(page_title='BaMFA Studio',layout='wide')


def install(d):
    st.session_state.base=copy.deepcopy(d)
    st.session_state.revision=st.session_state.get('revision',0)+1
    st.session_state.bank={stock_key(int(k)):copy.deepcopy(v) for k,v in d['stocks'].items()}
    st.session_state.bank.update({flow_key(f['source'],f['target']):{k:f[k] for k in ('mu','sigma','observed','tau')} for f in d['flows']})
    st.session_state.pop('input_signature',None)
    st.session_state.pop('result',None)


def clean(x):
    return None if pd.isna(x) else float(x)


def numeric_editor(k):
    return st.column_config.NumberColumn(k,format='%.6g')


if 'base' not in st.session_state: install(starter())
base=st.session_state.base; rev=st.session_state.revision
st.title('BaMFA Studio')
st.caption('v0.2.0 · Development prototype')
st.markdown('[BaMFAHub](https://bamfahub.github.io/) · [User guide](https://bamfahub.github.io/user-guide/) · [Wang et al. (2024)](https://doi.org/10.1111/jiec.13550)')
a,b,c=st.columns([3,1,1])
a.write('Build a material system, specify inputs, and examine Bayesian estimates.')
if b.button('Load tutorial',use_container_width=True): install(tutorial()); st.rerun()
if c.button('New system',use_container_width=True): install(starter()); st.rerun()

# Stable editor inputs: changes to topology receive a fresh widget key.
unit,period=st.columns([1,3]); unit=unit.text_input('Mass unit',base['unit'],key=f'unit{rev}',max_chars=80); period=period.text_input('Accounting period',base['period'],key=f'period{rev}',max_chars=80)
head=st.container()
with st.expander('Process settings',expanded=True):
    st.caption('Select change in stock to estimate Sᵢ. Select mass balance for processes subject to a zero balance target. Without a stock variable, change in stock is set to zero; boundary processes need not have a balance row.')
    pf=pd.DataFrame([{'Process':f"P{p['id']}",'Name':p['name'],'Change in stock':p['stock'],'Mass balance':p['balance'],'Balance SD':p['balance_sd']} for p in base['processes']])
    pe=st.data_editor(pf,key=f'processes{rev}',hide_index=True,disabled=['Process'],use_container_width=True,
        column_config={'Name':st.column_config.TextColumn('Name',max_chars=80,required=True),'Balance SD':numeric_editor('Balance SD')})
ps=[dict(id=p['id'],name=str(r['Name']) if pd.notna(r['Name']) else '',stock=bool(r['Change in stock']),balance=bool(r['Mass balance']),balance_sd=clean(r['Balance SD'])) for p,(_,r) in zip(base['processes'],pe.iterrows())]
fs=copy.deepcopy(base['flows'])
keys=[stock_key(p['id']) for p in ps if p['stock']]+[flow_key(f['source'],f['target']) for f in fs]
for p in ps:
    if p['stock']: st.session_state.bank.setdefault(stock_key(p['id']),variable(0.,10.))
# Recreate the table only when the active rows change. Use the last edited values, not defaults.
signature=tuple(keys)
if st.session_state.get('input_signature')!=signature:
    st.session_state.input_signature=signature
    st.session_state.input_revision=st.session_state.get('input_revision',0)+1
    st.session_state.input_base=pd.DataFrame([{'Variable':k,'Prior μ':st.session_state.bank[k]['mu'],'Prior σ':st.session_state.bank[k]['sigma'],
                'Observed':st.session_state.bank[k]['observed'],'Noise SD':st.session_state.bank[k]['tau']} for k in keys]).astype({k:'float64' for k in ('Prior μ','Prior σ','Observed','Noise SD')})

st.subheader('Model inputs')
st.caption(f'Quantities in {unit or "the selected mass unit"} over the accounting period. μ and σ are normal distribution parameters before truncation for flows. Leave both observation fields blank when no observation is available.')
e=st.data_editor(st.session_state.input_base,key=f'inputs{st.session_state.input_revision}',hide_index=True,disabled=['Variable'],use_container_width=True,
                 column_config={k:numeric_editor(k) for k in ('Prior μ','Prior σ','Observed','Noise SD')})
for _,r in e.iterrows():
    st.session_state.bank[r['Variable']]=dict(mu=clean(r['Prior μ']),sigma=clean(r['Prior σ']),observed=clean(r['Observed']),tau=clean(r['Noise SD']))
for f in fs: f.update(st.session_state.bank[flow_key(f['source'],f['target'])])
d=dict(unit=unit,period=period,processes=ps,flows=fs,stocks={str(p['id']):copy.deepcopy(st.session_state.bank[stock_key(p['id'])]) for p in ps if p['stock']},next_id=base['next_id'])
m=None; error=None
try: m=design(d)
except (ValueError,KeyError,TypeError,OverflowError) as exc: error=str(exc)
ids=[p['id'] for p in ps]; names={p['id']:f"P{p['id']} · {p['name']}" for p in ps}

def change(new):
    install(new); st.rerun()

with st.sidebar:
    st.header('System editor')
    st.caption(f'{len(ps)}/{MAX_PROCESSES} processes · {len(fs)}/{MAX_FLOWS} flows')
    with st.form('add_process'):
        st.subheader('Add process')
        name=st.text_input('Process name',value=f'Process {d["next_id"]}',max_chars=80)
        connection=st.selectbox('Connect from', [None]+ids,format_func=lambda i:'No connection' if i is None else names[i])
        stock=st.checkbox('Estimate change in stock')
        balance=st.checkbox('Apply mass balance')
        add=st.form_submit_button('Add process',use_container_width=True,disabled=len(ps)>=MAX_PROCESSES)
    if add:
        if not name.strip(): st.error('Enter a process name.')
        elif connection is not None and len(fs)>=MAX_FLOWS: st.error('Flow limit reached.')
        else:
            new=copy.deepcopy(d); i=new['next_id']; new['next_id']+=1
            new['processes'].append(process(i,name.strip(),stock,balance))
            if stock: new['stocks'][str(i)]=variable(0.,10.)
            if connection is not None: new['flows'].append(flow(connection,i))
            change(new)
    with st.form('add_flow'):
        st.subheader('Add flow')
        source=st.selectbox('From',ids,index=0,format_func=names.get)
        target=st.selectbox('To',ids,index=1,format_func=names.get)
        add=st.form_submit_button('Add flow',use_container_width=True,disabled=len(fs)>=MAX_FLOWS)
    if add:
        if source==target: st.error('Select two different processes.')
        elif any((f['source'],f['target'])==(source,target) for f in fs): st.error('This directed flow already exists.')
        else:
            new=copy.deepcopy(d); new['flows'].append(flow(source,target)); change(new)
    with st.expander('Remove flow or process'):
        fidx=st.selectbox('Flow',list(range(len(fs))),format_func=lambda i:flow_key(fs[i]['source'],fs[i]['target'])) if fs else None
        if st.button('Remove flow',disabled=len(fs)<=1):
            new=copy.deepcopy(d); del new['flows'][fidx]; change(new)
        pid=st.selectbox('Process',ids,format_func=names.get)
        st.caption('Removing a process also removes all its connected flows and stock inputs.')
        if st.button('Remove process',disabled=len(ps)<=2):
            new=copy.deepcopy(d); new['processes']=[p for p in ps if p['id']!=pid]; new['flows']=[f for f in fs if pid not in (f['source'],f['target'])]; new['stocks'].pop(str(pid),None)
            if not new['flows']: st.error('Keep at least one flow. Add another connection before removing this process.')
            else: change(new)
    st.divider(); st.subheader('Save or open a model')
    st.download_button('Download model JSON',json.dumps(d,indent=2,allow_nan=False) if m is not None else '', 'bamfa-model.json','application/json',use_container_width=True,disabled=m is None)
    uploaded=st.file_uploader('Open model JSON',type=['json'])
    if st.button('Load file',disabled=uploaded is None,use_container_width=True):
        try:
            if uploaded.size>250000: raise ValueError('Model file exceeds 250 kB.')
            new=json.loads(uploaded.getvalue()); design(new); change(new)
        except (ValueError,KeyError,TypeError,AttributeError,OverflowError) as exc: st.error(f'Invalid model file: {exc}')

with head:
    st.subheader('Material system')
    n1,n2,n3,n4=st.columns(4); n1.metric('Processes',len(ps)); n2.metric('Flows',len(fs)); n3.metric('Active variables',len(keys)); n4.metric('Mass balance rows',sum(p['balance'] for p in ps))
    g,s=st.tabs(['Directed network','Prior Sankey'])
    with g:
        st.graphviz_chart(dot_graph(d),use_container_width=True)
        st.caption('Arrows identify possible flows, not estimated quantities. Thick process borders identify mass balance rows.')
    with s:
        if m is None: st.info('Complete valid model inputs to display the prior Sankey.')
        else:
            fig=sankey(d,m,prior_means(m),'Prior mean flows')
            st.plotly_chart(fig,use_container_width=True,key='prior_sankey')
            st.caption('Widths are means of the truncated flow priors, not observed or reconciled flows. Changes in stock and balance residuals are reported separately.')
            st.download_button('Download prior Sankey',fig.to_html(include_plotlyjs=True),'prior-sankey.html','text/html')

if error: st.error(error)
else:
    if not len(m['Y']): st.info('Add at least one observation or mass balance condition to enable sampling.')
    notes=warnings_for(d,m)
    with st.expander('Model checks',expanded=bool(notes)):
        st.write(f'{len(m["Y"])} data and balance rows · {len(m["keys"])} latent variables')
        if not notes: st.write('No structural warnings.')
        for note in notes: st.write('• '+note)
        st.caption('Matrix rank is a linear information check, not a convergence or posterior identifiability certificate.')

st.subheader('Sampling')
a,b,c=st.columns(3); chains=a.selectbox('Chains',[2,4]); draws=b.selectbox('Posterior draws per chain',[250,500,1000,2000],index=1); tune=c.selectbox('Tuning iterations per chain',[250,500,1000,2000],index=1)
st.caption(f'Only runs on request. One worker, {TIMEOUT_SECONDS // 60}-minute time limit per run. Results are exploratory and require convergence checks.')
if st.button('Run model',type='primary',disabled=m is None or not len(m['Y'])):
    st.session_state.pop('result',None)
    try:
        with st.spinner('Sampling posterior and posterior predictive distributions…'):
            res=run_isolated(d,draws,tune,chains)
        st.session_state.result=dict(fingerprint=fingerprint(d),data=copy.deepcopy(d),res=res,settings=(chains,draws,tune))
    except Exception as exc: st.error(str(exc))

r=st.session_state.get('result')
if r and (m is None or r['fingerprint']!=fingerprint(d)):
    st.info('Model inputs changed. Run the model again to update posterior results.')
elif r:
    res=r['res']; samples=res['samples']; sm=summary(samples); unit=d['unit']; settings=r['settings']
    st.subheader('Results'); st.caption(f'Completed run: {settings[0]} chains, {settings[1]} draws and {settings[2]} tuning iterations per chain.')
    diag=pd.DataFrame(res['diagnostics'],columns=['R-hat','ESS bulk','ESS tail'],index=m['keys']); div=int(res['divergences'])
    if div or not np.isfinite(diag.to_numpy()).all() or (diag['R-hat']>=1.01).any() or (diag[['ESS bulk','ESS tail']]<100).any().any():
        st.warning('Sampling diagnostics need review before interpreting these estimates.')
    tabs=st.tabs(['Posterior Sankey','Posterior estimates','Predictive checks','Sampling diagnostics'])
    with tabs[0]:
        fig=sankey(d,m,sm[:,0],'Posterior mean flows',sm[:,2:4]); st.plotly_chart(fig,use_container_width=True,key='posterior_sankey')
        st.download_button('Download interactive Sankey',fig.to_html(include_plotlyjs=True),'posterior-sankey.html','text/html')
        st.caption('Link widths are posterior means. Hover for 95% HDIs. Stock changes and residuals are not physical links in this diagram.')
        rows=[]
        for p in ps:
            i=p['id']; inc=sum(sm[m['keys'].index(flow_key(f['source'],f['target'])),0] for f in fs if f['target']==i); out=sum(sm[m['keys'].index(flow_key(f['source'],f['target'])),0] for f in fs if f['source']==i)
            stock=sm[m['keys'].index(stock_key(i)),0] if p['stock'] else (0. if p['balance'] else None)
            rows.append([names[i],inc,out,stock,stock-inc+out if p['balance'] else None])
        st.dataframe(pd.DataFrame(rows,columns=['Process',f'Inflow ({unit})',f'Outflow ({unit})',f'Stock change ({unit})',f'Balance residual ({unit})']),hide_index=True,use_container_width=True)
    with tabs[1]:
        table=pd.DataFrame(sm,columns=['Mean','SD','95% HDI lower','95% HDI upper'],index=m['keys']); st.dataframe(table,use_container_width=True); st.download_button('Download posterior summary',table.to_csv(),'posterior-summary.csv','text/csv')
        key=st.selectbox('Variable',m['keys']); i=m['keys'].index(key); v=samples[:,i]; mu,sd=m['mu'][i],m['sigma'][i]; isstock=i<m['ns']; lower=min(mu-4*sd,v.min()) if isstock else 0.; upper=max(mu+4*sd,v.max()); x=np.linspace(lower,upper,400)
        density=norm.pdf(x,mu,sd) if isstock else truncnorm.pdf(x,-mu/sd,np.inf,loc=mu,scale=sd)
        fig=go.Figure(go.Histogram(x=v,histnorm='probability density',name='Posterior',marker_color='#376D9D',opacity=.65)); fig.add_scatter(x=x,y=density,name='Prior',line=dict(color='#677786')); fig.add_vrect(x0=sm[i,2],x1=sm[i,3],fillcolor='#003E74',opacity=.08,line_width=0,annotation_text='95% HDI'); obs=st.session_state.bank[key]['observed']
        if obs is not None: fig.add_vline(x=obs,line_color='#B83B32',line_dash='dash',annotation_text=f'Observed: {obs:g}')
        fig.update_layout(xaxis_title=f'Quantity ({unit})',yaxis_title='Density',bargap=.03); st.plotly_chart(fig,use_container_width=True,key='density')
    with tabs[2]:
        pp=pd.DataFrame(predictive_summary(res['rep'],m['Y']),columns=['Target','95% predictive HDI lower','95% predictive HDI upper','Bayesian p-value'],index=m['labels']); st.dataframe(pp,use_container_width=True); st.download_button('Download predictive checks',pp.to_csv(),'predictive-checks.csv','text/csv')
        st.latex(r'\mathit{pval}_i=P(Y_i^{\mathrm{rep}}\geq Y_i\mid\boldsymbol Y)')
        st.write('Values below 0.05 or above 0.95 suggest potential inconsistencies (Wang et al., 2024, Equation 18).')
        bi=np.flatnonzero(np.asarray(m['kinds'])=='balance')
        if len(bi):
            residual=samples@m['X'][bi].T; st.write('Posterior mass balance residuals (without predictive noise)'); st.dataframe(pd.DataFrame(summary(residual),columns=['Mean','SD','95% HDI lower','95% HDI upper'],index=[m['labels'][j] for j in bi]),use_container_width=True)
    with tabs[3]:
        st.write(f'Divergent transitions: **{div}**'); st.dataframe(diag,use_container_width=True)
        i=m['keys'].index(st.selectbox('Trace variable',m['keys'])); fig=go.Figure()
        for j,v in enumerate(res['chain_samples'][:,:,i]): fig.add_scatter(y=v,mode='lines',name=f'Chain {j+1}',line=dict(width=1))
        fig.update_layout(xaxis_title='Draw',yaxis_title=unit); st.plotly_chart(fig,use_container_width=True,key='trace')
        with st.expander('Design matrix and data'):
            st.dataframe(pd.DataFrame(m['X'],columns=m['keys'],index=m['labels']),use_container_width=True); st.dataframe(pd.DataFrame({'Target':m['Y'],'Noise SD':m['tau']},index=m['labels']),use_container_width=True)
