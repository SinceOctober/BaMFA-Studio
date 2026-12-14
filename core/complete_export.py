"""Portable full project download and read-only posterior figures."""
import html
import io
import gzip
import numpy as np
import pandas as pd
import zipfile

import plotly.graph_objects as go
from .editor import save_edited_project
from .project_archive import load_project_archive
from .result_view import network_links, interval_overview
from . import inference as inf


def sankey_figure(idata, ids, snapshot, font=14):
    names, links, node_ids = network_links(idata, ids, snapshot)
    if not links:
        return None
    # Short display labels avoid collision; full names remain in hover and metadata.
    labels = [html.escape(n if len(n)<=17 else (n[:14]+'…')) for n in names]
    node = dict(label=labels, customdata=[html.escape(f'{i} · {n}') for i,n in zip(node_ids,names)],
                hovertemplate='%{customdata}<extra></extra>', pad=34, thickness=19,
                color='#456b89', line={'color':'#36546b','width':.5})
    arrangement='snap'
    # Fixed positions only for the exact original example topology, including recycle.
    from .demo_project import FLOWS, NAMES
    expected={(f'F{i:02d}',f'P{a}',f'P{b}') for i,(a,b,*_) in enumerate(FLOWS)}
    actual={(f['id'],f['source'],f['target']) for f in snapshot['flows']}
    if actual==expected and node_ids==[f'P{i}' for i in range(10)] and names==list(NAMES):
        node.update(x=[.02,.02,.21,.39,.57,.72,.87,.79,.98,.98],
                    y=[.22,.59,.32,.25,.30,.29,.28,.68,.49,.75])
        node['label']=['Primary supply','Imports','Casting','Fabrication','In-use products','Collection','Sorting','Remelting','Exports','Disposal / losses']
        arrangement='fixed'
    fig=go.Figure(go.Sankey(arrangement=arrangement,node=node,link={
        'source':[x[0] for x in links], 'target':[x[1] for x in links], 'value':[x[2] for x in links],
        'customdata':[html.escape(f'{x[3]} · {names[x[0]]} → {names[x[1]]}') for x in links],
        'color':['rgba(24,130,111,0.40)' if node_ids[x[0]]=='P7' and node_ids[x[1]]=='P2' and arrangement=='fixed' else 'rgba(91,119,145,0.31)' for x in links],
        'hovertemplate':'%{customdata}<br>%{value:.4g}<extra></extra>'}))
    fig.update_layout(template='plotly_white',font={'size':min(font,16),'color':'#172d40'},
                      title=f'Posterior mean flows · {html.escape(snapshot["unit"])} / {html.escape(snapshot["period"])}',
                      height=680,margin={'l':35,'r':100,'t':65,'b':35},paper_bgcolor='white')
    return fig


def interval_figure(idata, ids, selected, snapshot, font=14):
    table=interval_overview(idata,ids,selected)
    names={x['id']:x['name'] for x in snapshot['processes']} if snapshot else {}
    labels={f['id']:f"{f['id']} · {names[f['source']]} → {names[f['target']]}" for f in snapshot['flows']} if snapshot else {}
    fig=go.Figure()
    for j,r in enumerate(table.itertuples(index=False)):
        y=html.escape(labels.get(r.variable_id,r.variable_id))
        fig.add_scatter(x=[r.lower,r.upper],y=[y,y],mode='lines',line={'color':'#587993','width':3},name='95% HDI',showlegend=j==0,hovertemplate='%{y}: %{x:.4g}<extra>95% HDI</extra>')
    fig.add_scatter(x=table['mean'],y=[html.escape(labels.get(v,v)) for v in table.variable_id],mode='markers',marker={'color':'#003E74','size':8},name='Posterior mean',hovertemplate='%{y}: %{x:.4g}<extra>Posterior mean</extra>')
    axis=f"{snapshot['unit']} / {snapshot['period']}" if snapshot else 'Original model unit (see saved metadata)'
    fig.update_layout(template='plotly_white',xaxis_title=html.escape(axis),yaxis={'autorange':'reversed'},font={'size':font},height=max(300,40*len(selected)+100),margin={'l':10,'r':10,'t':25,'b':45},legend={'orientation':'h'})
    return fig,table


def complete_download(project, archive, run_id):
    """Every archived run and selected-run charts, with one reopenable BAMFA."""
    payload=save_edited_project(project,archive)
    verified=load_project_archive(payload)
    run=next(r for r in verified.project.result_manifests if r.id==run_id)
    idata,meta=inf.load_run(verified.project,verified,run_id)
    snapshot=meta.get('provenance',{}).get('network')
    if not snapshot and run.status=='current': snapshot=inf.network_snapshot(project)
    entries={'project.bamfa':payload, **verified.result_files}
    notes=['# BaMFA Studio – complete results download','',
           'Keep project.bamfa: it contains the model and every saved run.','Open BaMFA Studio → Project → Open a .bamfa project → select project.bamfa → Open selected project.','Then select Results history. No new inference is necessary.','',
           f'Charts in visualisations/ describe selected run `{run_id}` ({run.status}). All saved runs and numeric artifacts are preserved in project.bamfa and results/.',
           'HTML charts are standalone and open offline in a browser. The interval overview exports up to the first 25 quantities; other quantities remain in the numeric archive.','A completed run is not necessarily converged. Inspect diagnostics.','']
    if snapshot:
        try:
            fig=sankey_figure(idata,run.variable_ids,snapshot)
            if fig is not None: entries['visualisations/sankey.html']=fig.to_html(include_plotlyjs=True).encode()
        except (ValueError, KeyError, TypeError) as exc:
            notes.append(f'Sankey unavailable: {exc}')
    else:
        notes.append('Historical topology unavailable; no Sankey generated.')
    from .display_labels import network_graph, render_network_image
    graph,_=network_graph(project,[p.id for p in project.processes],False,16,canvas='Expanded')
    entries['visualisations/current-model.dot']=graph.source.encode()
    try:
        entries['visualisations/current-model.svg']=render_network_image(graph,'svg')
    except (RuntimeError, ValueError) as exc:
        notes.append(f'Current model SVG unavailable: {exc}. DOT is included.')
    notes.append('current-model.dot / .svg depict the current editable model, not necessarily the selected historical run.')
    theta=inf.theta_array(idata,run.variable_ids)
    if theta.size<=2_000_000:
        array=theta.values
        frame=pd.DataFrame(array.reshape(-1,array.shape[2]),columns=list(run.variable_ids))
        frame.insert(0,'draw',np.tile(np.arange(1,array.shape[1]+1),array.shape[0]))
        frame.insert(0,'chain',np.repeat(np.arange(1,array.shape[0]+1),array.shape[1]))
        entries['visualisations/selected-run-draws.csv.gz']=gzip.compress(frame.to_csv(index=False).encode())
    else:
        notes.append('Large run: all draws remain available in the posterior NPZ; CSV expansion omitted.')
    if theta.shape[0]*theta.shape[1]>=2:
        try:
            fig,table=interval_figure(idata,run.variable_ids,run.variable_ids[:25],snapshot)
            entries['visualisations/intervals.html']=fig.to_html(include_plotlyjs=True).encode()
            entries['visualisations/intervals.csv']=table.to_csv(index=False).encode()
        except ValueError as exc: notes.append(f'Interval chart unavailable: {exc}')
    entries['README.md']='\n'.join(notes).encode()
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,data in entries.items(): z.writestr(name,data)
    return buffer.getvalue()
