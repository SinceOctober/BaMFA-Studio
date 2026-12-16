"""BaMFA Studio native workspace. No automatic sampling."""
from dataclasses import replace
import re
import hashlib

import pandas as pd
import streamlit as st

from core import editor as ed
from core.demo_project import aluminium_demo
from core.batch_ui import batch_workspace
from core.prior_comparison_ui import prior_comparison_page
from core import schema as s
from core.fingerprint import refresh_result_status
from core.migration import open_project_file
from core.legacy_import import AL_FILES
from core.project_archive import MAX_ARCHIVE_BYTES
from core.validation import validate_project
from core.version import VERSION
from core.display_labels import workspace_labels, process_label, network_graph, render_network_image, network_viewport
from core.workspace_ui import display_preferences, inference_page, results_page

st.set_page_config(page_title='BaMFA Studio', layout='wide')


def install(project, archive=None):
    if project.model_kind != s.ModelKind.BAMFA: raise ValueError('This version supports mass-only BaMFA.')
    st.session_state['v2_project'] = refresh_result_status(project)
    st.session_state['v2_archive'] = archive
    st.session_state['v2_revision'] = st.session_state.get('v2_revision',0)+1
    st.session_state.pop('v2_validation',None)
    st.session_state.pop('v2_download',None)
    st.session_state.pop('complete_export',None)
    st.session_state.pop('last_completed_run',None)
    st.session_state.pop('network_export_bytes',None)
    st.session_state.pop('network_export_key',None)


def apply(operation,*args,**kwargs):
    try:
        updated=operation(st.session_state.v2_project,*args,**kwargs)
    except (ValueError,TypeError,KeyError,NotImplementedError,OverflowError) as exc:
        st.error(str(exc)); return
    install(updated,st.session_state.v2_archive)
    st.rerun()


def open_upload(upload):
    if upload is None: raise ValueError('Select a project file first.')
    opened=open_project_file(upload.getvalue(),upload.name)
    install(opened.archive.project,opened.archive)


def import_case(case, uploads, unit, noise, ratios):
    if not uploads: raise ValueError('Select the input file(s).')
    names=[f.name for f in uploads]
    if len(names)!=len(set(names)): raise ValueError('Duplicate file names.')
    if sum(f.size for f in uploads)>MAX_ARCHIVE_BYTES: raise ValueError('Input exceeds 100 MB.')
    return ed.import_case_files(case,{f.name:f.getvalue() for f in uploads},unit=unit,noise_mode=noise,ratios_enabled=ratios)


if 'v2_project' not in st.session_state: install(ed.new_project())
p=st.session_state.v2_project
rev=st.session_state.v2_revision
native=p.model_kind==s.ModelKind.BAMFA and p.profile_id=='native-bamfa' and not p.source_records and not p.prior_evidence
proc={x.id:x.name for x in p.processes}
variables={v.id:v for v in p.variables}
process_alias, variable_alias = workspace_labels(p)

def plabel(id):
    return process_label(id,proc,process_alias)
priors={x.variable_id:x for x in p.resolved_parameters.priors} if p.resolved_parameters else {}
noises={x.id:x for x in p.resolved_parameters.noise_specifications} if p.resolved_parameters else {}

def vlabel(id):
    v=variables[id]
    if v.role==s.VariableRole.FLOW: return f'{variable_alias[id]} · {plabel(v.source_process_id)} → {plabel(v.target_process_id)}'
    return f'{variable_alias[id]} · Δ stock: {plabel(v.process_id)}'

st.title('BaMFA Studio')
st.caption(f'v{VERSION} · Schema v2')
with st.sidebar:
    st.header('Workspace')
    with st.expander('Quick start · aluminium example', expanded=True):
        st.caption('Original synthetic data: 10 processes, 20 flows. Download your current project before replacing it.')
        if st.button('Load aluminium example', key='load-aluminium-demo'):
            install(aluminium_demo())
            st.session_state['workspace_page']='Material system'
            st.rerun()
    page=st.radio('Page',['Project','Material system','Data & priors','Validation','Inference','Results history','Prior comparison'],index=1,key='workspace_page',label_visibility='collapsed')
    st.divider()
    st.caption(p.name)
    st.caption(f'{p.profile_id} · {p.period} · {p.unit_system}')
    st.caption('Save a project download before replacing it or closing the browser.')
    with st.expander('Display settings'):
        font_px=display_preferences()

if page=='Project':
    st.subheader('Project files')
    st.info('Opening or creating a project replaces the current workspace. Download changes first.')
    with st.expander('New project'):
        with st.form('new_project'):
            name=st.text_input('Project name','Untitled BaMFA project')
            unit=st.text_input('Mass unit','t'); period=st.text_input('Accounting period','One year')
            if st.form_submit_button('Create new project'):
                try: install(ed.new_project(name,unit,period)); st.rerun()
                except (ValueError,TypeError) as exc: st.error(str(exc))
    upload=st.file_uploader('Open a .bamfa project or legacy .json',type=['bamfa','json'],key='v2_open')
    if st.button('Open selected project'):
        try: open_upload(upload); st.rerun()
        except Exception as exc: st.error(f'Unable to open project: {exc}')
    with st.expander('Import a reference case'):
        case=st.selectbox('Case',['Aluminium','Wood','Construction'])
        with st.form(f'import-{case}'):
            unit=st.text_input('Computational mass unit',value='kt' if case=='Construction' else '')
            st.caption('Units are labels, not automatic conversions. Wood imports use the audited computational scale.')
            noise=st.selectbox('Noise mode',['fixed','hierarchical'])
            ratios=st.checkbox('Enable ratio likelihood',value=case!='Aluminium')
            if case!='Wood': st.caption('Required files: '+', '.join(AL_FILES.values() if case=='Aluminium' else ed.CONSTRUCTION_FILES))
            uploads=st.file_uploader('Reference input files',type=['xlsx','xlsm'] if case=='Wood' else ['txt'],accept_multiple_files=True,key=f'files-{case}')
            if st.form_submit_button('Import case'):
                try: install(import_case(case,uploads,unit,noise,ratios)); st.rerun()
                except Exception as exc: st.error(f'Unable to import case: {exc}')
    with st.form(f'rename-project-{rev}'):
        name=st.text_input('Current project name',p.name)
        if st.form_submit_button('Rename project'): apply(lambda q: ed._checked(replace(q,name=name.strip())))
    if st.button('Prepare project download',type='primary'):
        try: st.session_state['v2_download']=ed.save_edited_project(p,st.session_state.v2_archive)
        except Exception as exc: st.error(f'Cannot prepare archive: {exc}')
    if 'v2_download' in st.session_state:
        filename=re.sub(r'[^A-Za-z0-9._-]+','-',p.name).strip('.-') or 'project'
        st.download_button('Download .bamfa',st.session_state.v2_download,file_name=filename+'.bamfa',mime='application/zip')

elif page=='Material system':
    st.subheader('Material system')
    a,b,c,d=st.columns(4)
    a.metric('Processes',len(p.processes)); b.metric('Flows',sum(v.role==s.VariableRole.FLOW for v in p.variables)); c.metric('Latent quantities',sum(v.status==s.VariableStatus.LATENT for v in p.variables)); d.metric('Groups',len(p.process_groups))
    selected=st.multiselect('Network processes',list(proc),default=list(proc),format_func=plabel,key=f'network-{rev}')
    show_zero=st.checkbox('Include structural-zero flows',value=False)
    with st.expander('Network display & export'):
        col1,col2=st.columns(2)
        direction=col1.radio('Layout direction',['Left to right','Top to bottom'],horizontal=True,key='network-direction')
        graph_font=col2.slider('Network font size',10,32,font_px,key='network-font')
        canvas=col1.radio('Canvas',['Compact','Expanded'],horizontal=True,key='network-canvas')
        flow_labels=col2.checkbox('Show flow IDs',True,key='network-flow-labels')
        zoom=col2.slider('Network zoom (%)',50,200,100,step=10,key='network-zoom')
        st.caption('Scroll the canvas to inspect large graphs. Font size and zoom are independent; neither changes the model.')
    dot, isolated=network_graph(p,selected,show_zero,graph_font,direction='LR' if direction=='Left to right' else 'TB',canvas=canvas,show_flow_labels=flow_labels)
    try:
        from streamlit.components.v1 import html
        svg = render_network_image(dot, 'svg')
        height = 760 if canvas=='Expanded' else 520
        html(network_viewport(svg,zoom,height),height=height,scrolling=False)
    except (RuntimeError,ValueError) as exc:
        st.warning(f'Natural-size preview unavailable: {exc}. Showing fit-to-width fallback.')
        st.graphviz_chart(dot,use_container_width=True)
    with st.expander('Download network diagram'):
        st.download_button('Download DOT',dot.source.encode('utf-8'),file_name='network.dot',mime='text/vnd.graphviz')
        fmt=st.radio('Image format',['SVG','PNG'],horizontal=True,key='network-image-format')
        digest=hashlib.sha256(dot.source.encode('utf-8')).hexdigest()
        export_key=(digest,fmt)
        if st.session_state.get('network_export_key')!=export_key:
            st.session_state.pop('network_export_bytes',None)
            st.session_state.pop('network_export_key',None)
        if st.button('Prepare network image'):
            try:
                st.session_state['network_export_bytes']=render_network_image(dot,fmt.lower())
                st.session_state['network_export_key']=export_key
            except (RuntimeError,ValueError) as exc: st.error(str(exc))
        if st.session_state.get('network_export_key')==export_key:
            st.download_button('Download '+fmt,st.session_state['network_export_bytes'],file_name='network.'+fmt.lower(),mime='image/svg+xml' if fmt=='SVG' else 'image/png')
    st.caption('Flow arrows show direction; dashed edges are fixed or structural-zero quantities. For dense networks, select a subset of processes above.')
    if isolated:
        st.caption('No visible flow connections: '+', '.join(plabel(id) for id in isolated)+'. Add a directed flow below to connect a process, or change the network filter.')
    st.dataframe(pd.DataFrame([{'ID':process_alias[x.id],'Name':x.name} for x in p.processes]),hide_index=True,use_container_width=True)
    st.dataframe(pd.DataFrame([{'ID':variable_alias[v.id],'Quantity':vlabel(v.id),'Status':v.status.value,'Fixed value':v.fixed_value,'Unit':v.unit} for v in p.variables]),hide_index=True,use_container_width=True)
    if any(k!=v for aliases in (process_alias,variable_alias) for k,v in aliases.items()):
        with st.expander('Technical identifiers'):
            st.caption('Display IDs follow the current project order and can change after deletion. Internal IDs remain unchanged in project files, references and result exports.')
            st.dataframe(pd.DataFrame([{'Kind':kind,'Display ID':v,'Internal ID':k} for kind,aliases in (('Process',process_alias),('Quantity',variable_alias)) for k,v in aliases.items()]),hide_index=True,use_container_width=True)
    if proc:
        with st.form(f'rename-process-{rev}'):
            id=st.selectbox('Process to rename',list(proc),format_func=plabel)
            name=st.text_input('New process name')
            if st.form_submit_button('Rename process'): apply(ed.rename_process,id,name)
    if not native: st.info('Imported case topology is protected in this version. Edit its resolved priors, observations and noise in Data & priors.')
    else:
        with st.expander('Add process',expanded=True):
            with st.form(f'process-{rev}'):
                name=st.text_input('Process name')
                if st.form_submit_button('Add process'): apply(ed.add_process,name)
        if proc:
            with st.expander('Add flow or stock change',expanded=True):
                role=st.radio('Quantity type',['Directed flow','Stock change'],horizontal=True)
                with st.form(f'variable-{role}-{rev}'):
                    first=st.selectbox('Source' if role=='Directed flow' else 'Process',list(proc),index=max(0,len(proc)-2) if role=='Directed flow' else 0,format_func=plabel)
                    target=st.selectbox('Destination',list(proc),index=len(proc)-1,format_func=plabel) if role=='Directed flow' else None
                    status=st.selectbox('Variable status',['latent','fixed','structural_zero'])
                    value=st.number_input('Fixed value (used only for fixed status)',value=0.)
                    if st.form_submit_button('Add quantity'):
                        kwargs={'source':first,'target':target} if target is not None else {'process':first}
                        apply(ed.add_variable,**kwargs,status=status,fixed_value=value)
            with st.expander('Process groups'):
                with st.form(f'groups-{rev}'):
                    name=st.text_input('Group name')
                    members=st.multiselect('Members',list(proc),format_func=plabel)
                    if st.form_submit_button('Add group'): apply(ed.add_group,name,members)
            with st.expander('Mass balance'):
                with st.form(f'balance-{rev}'):
                    pid=st.selectbox('Process',list(proc),format_func=plabel)
                    enabled=st.checkbox('Enable mass balance',value=True)
                    sd=st.number_input('Balance SD',min_value=1e-9,value=1.)
                    if st.form_submit_button('Apply balance'): apply(ed.set_balance,pid,enabled,sd)
        with st.expander('Remove unused entities'):
            if variables:
                id=st.selectbox('Variable',list(variables),format_func=vlabel,key=f'remove-var-{rev}')
                if st.button('Remove selected variable'): apply(ed.remove_variable,id)
            if proc:
                id=st.selectbox('Process',list(proc),format_func=plabel,key=f'remove-proc-{rev}')
                if st.button('Remove selected process'): apply(ed.remove_process,id)
    if p.process_groups: st.dataframe(pd.DataFrame([{'Group':g.id,'Name':g.name,'Members':', '.join(process_alias[id] for id in g.member_process_ids)} for g in p.process_groups]),hide_index=True,use_container_width=True)
    if p.constraints: st.dataframe(pd.DataFrame([{'Constraint':c.id,'Process':process_alias.get(c.process_id,c.process_id),'Type':c.kind.value,'Enabled':c.enabled,'Target':c.target,'Noise':c.noise_specification_id} for c in p.constraints]),hide_index=True,use_container_width=True)

elif page=='Data & priors':
    st.subheader('Data and uncertainty')
    st.caption('Prior scale is a standard deviation, not variance. A measured zero is not a structural zero. Explicit edits do not silently re-resolve imported prior/noise rules.')
    def commit_batch(candidate):
        install(candidate, st.session_state.v2_archive)
        st.rerun()
    batch_workspace(p, rev, commit_batch)
    latent=[v.id for v in p.variables if v.status==s.VariableStatus.LATENT]
    st.dataframe(pd.DataFrame([{'Variable':vlabel(id),'Distribution':priors[id].distribution if id in priors else 'Unspecified','Location':priors[id].location if id in priors else None,'SD':priors[id].scale if id in priors else None} for id in latent]),hide_index=True,use_container_width=True)
    if latent:
        id=st.selectbox('Latent quantity to edit',latent,format_func=vlabel,key=f'prior-choice-{rev}')
        old=priors.get(id)
        with st.form(f'prior-{rev}-{id}'):
            location=st.number_input('Prior location',value=float(old.location) if old else 0.)
            sd=st.number_input('Prior SD',min_value=1e-9,value=float(old.scale) if old else 1.)
            if st.form_submit_button('Apply prior'): apply(ed.set_prior,id,location,sd)
    st.subheader('Observations')
    ratio_ids={r.id for r in p.ratio_expressions}
    st.dataframe(pd.DataFrame([{'ID':o.id,'Label':o.label,'Kind':'Ratio' if o.expression_id in ratio_ids else 'Linear','Expression':o.expression_id,'Value':o.value,'Status':o.status.value,'Unit':o.unit,'Noise':o.noise_specification_id} for o in p.observations]),hide_index=True,use_container_width=True)
    if p.observations:
        o_id=st.selectbox('Observation to edit',[o.id for o in p.observations],key=f'obs-choice-{rev}')
        o=next(o for o in p.observations if o.id==o_id)
        with st.form(f'obs-{rev}-{o_id}'):
            statuses=['observed','missing','disabled']
            status=st.selectbox('Observation status',statuses,index=statuses.index(o.status.value))
            value=st.number_input('Observed value (ignored for missing)',value=float(o.value) if o.value is not None else 0.)
            if st.form_submit_button('Apply observation'): apply(ed.set_observation,o_id,value,status)
        if native and st.button('Remove selected observation'): apply(ed.remove_observation,o_id)
    if native and variables:
        with st.expander('Add direct, aggregate or ratio observation'):
            kind=st.radio('Expression type',['Sum of quantities (one or more)','Ratio of two sums'])
            with st.form(f'new-observation-{rev}-{kind}'):
                label=st.text_input('Observation label')
                terms=st.multiselect('Numerator / sum terms',list(variables),format_func=vlabel)
                den=st.multiselect('Denominator terms',list(variables),format_func=vlabel) if kind.startswith('Ratio') else []
                value=st.number_input('Measured value',value=1.)
                sd=st.number_input('Observation SD',min_value=1e-9,value=0.1)
                if st.form_submit_button('Add observation'):
                    if kind.startswith('Ratio') and not den: st.error('Select at least one denominator term.')
                    else: apply(ed.add_observation,terms,value=value,sd=sd,label=label,denominator=den)
    with st.expander('Expression definitions'):
        st.dataframe(pd.DataFrame([{'ID':e.id,'Expression':f'{e.constant:g} + '+' + '.join(f'{t.coefficient:g} × {variable_alias.get(t.variable_id,t.variable_id)}' for t in e.terms),'Unit':e.unit} for e in p.linear_expressions]),hide_index=True,use_container_width=True)
        if p.ratio_expressions: st.dataframe(pd.DataFrame([{'ID':r.id,'Numerator':r.numerator_expression_id,'Denominator':r.denominator_expression_id} for r in p.ratio_expressions]),hide_index=True,use_container_width=True)
    st.subheader('Noise specifications')
    if noises:
        st.dataframe(pd.DataFrame([{'ID':n.id,'Distribution':n.distribution.value,'SD':n.fixed_sd,'Alpha':n.alpha,'Beta':n.beta,'Targets':', '.join(n.target_ids)} for n in noises.values()]),hide_index=True,use_container_width=True)
        id=st.selectbox('Noise specification',list(noises),key=f'noise-choice-{rev}'); n=noises[id]
        with st.form(f'noise-{rev}-{id}'):
            st.caption('This edit applies to every target listed for the selected noise specification.')
            if n.distribution==s.NoiseDistribution.FIXED:
                args={'sd':st.number_input('Fixed SD',min_value=1e-9,value=float(n.fixed_sd))}
            else:
                args={'alpha':st.number_input('Inverse Gamma alpha',min_value=1e-9,value=float(n.alpha)), 'beta':st.number_input('Inverse Gamma beta',min_value=1e-9,value=float(n.beta))}
            if st.form_submit_button('Apply noise'): apply(ed.set_noise,id,**args)

elif page=='Validation':
    st.subheader('Validate model')
    st.caption('Deterministic validation and compilation only. No MCMC or automatic inference.')
    draft=validate_project(p)
    st.write(f'Draft: {len(draft.errors)} errors · {len(draft.warnings)} warnings')
    if st.button('Validate for inference',type='primary'):
        st.session_state.pop('v2_validation',None)
        try:
            report,plan=ed.validate_model(p)
            st.session_state.v2_validation=(report,plan)
        except Exception as exc: st.error(f'Compilation failed: {exc}')
    if 'v2_validation' in st.session_state:
        report,plan=st.session_state.v2_validation
        if plan is not None:
            st.success('Model validation and deterministic compilation passed.')
            st.write(f'{len(plan.variable_ids)} latent variables · {len(plan.linear_rows)} linear rows · {sum(r.enabled for r in plan.ratio_rows)} enabled ratios')
            with st.expander('Compiled model and data export'):
                rows=plan.enabled_rows
                matrix=pd.DataFrame([r.numerator.coefficients for r in rows],columns=plan.variable_ids,index=[r.id for r in rows])
                matrix.insert(0,'constant',[r.numerator.constant for r in rows])
                st.caption('Numerators / linear rows; ratio rows also require the separate denominator matrix.')
                st.dataframe(matrix,use_container_width=True)
                st.download_button('Download numerator matrix',matrix.to_csv().encode(),'numerator-matrix.csv','text/csv')
                ratio=[r for r in rows if r.denominator is not None]
                if ratio:
                    den=pd.DataFrame([r.denominator.coefficients for r in ratio],columns=plan.variable_ids,index=[r.id for r in ratio])
                    den.insert(0,'constant',[r.denominator.constant for r in ratio])
                    st.download_button('Download ratio denominator matrix',den.to_csv().encode(),'ratio-denominators.csv','text/csv')
                targets=pd.DataFrame([{'ID':r.id,'Kind':r.kind,'Target':r.observed,'Distribution':r.distribution,'Noise ID':r.noise_id} for r in rows])
                st.download_button('Download targets and likelihood metadata',targets.to_csv(index=False).encode(),'targets.csv','text/csv')
        else: st.error('Model is not ready for inference.')
        for issue in report.issues: st.write(issue.format())

elif page=='Inference':
    inference_page(p,st.session_state.v2_archive,install,font_px)

elif page=='Prior comparison':
    prior_comparison_page(p)
else:
    results_page(p,st.session_state.v2_archive,font_px)
