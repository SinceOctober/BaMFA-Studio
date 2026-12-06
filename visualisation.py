"""Network structure and quantitative flow diagrams."""
import html
import json
import numpy as np
import plotly.graph_objects as go
from model import flow_key


def dot_graph(d):
    lines=['digraph {','graph [rankdir=LR, bgcolor="transparent", nodesep=.45, ranksep=.8];',
           'node [shape=box, style="rounded,filled", fillcolor="#F1F5F9", color="#003E74", fontname="Arial", margin=".16,.12"];',
           'edge [color="#003E74", fontname="Arial", fontsize=10, arrowsize=.8];']
    for p in d['processes']:
        i=p['id']; title=f"P{i}  {p['name']}"+ ('\nS'+str(i)+': Change in stock' if p['stock'] else '')
        style=', penwidth=2' if p['balance'] else ''
        lines.append(f'p{i} [label={json.dumps(title,ensure_ascii=False)}{style}];')
    for f in d['flows']:
        a,b=f['source'],f['target']; lines.append(f'p{a} -> p{b} [label="U{a},{b}"];')
    return '\n'.join(lines+['}'])


def sankey(d,m,values,title,intervals=None):
    """Only physical interprocess flows. No fictitious residual links."""
    ps=d['processes']; idx={p['id']:i for i,p in enumerate(ps)}
    keys={k:i for i,k in enumerate(m['keys'])}; fs=d['flows']; k=[keys[flow_key(f['source'],f['target'])] for f in fs]
    values=np.asarray(values,float); v=values[k]
    if not np.isfinite(v).all() or (v<0).any(): raise ValueError('Sankey flow widths must be finite and non-negative.')
    detail=[('95% HDI: {:.3g} to {:.3g} '.format(*intervals[i])+html.escape(d['unit'])) if intervals is not None else 'Prior distribution mean' for i in k]
    unit=html.escape(d['unit'])
    fig=go.Figure(go.Sankey(arrangement='snap',node=dict(label=[f"P{p['id']} · {html.escape(p['name'])}" for p in ps],color='#003E74',pad=22,thickness=20,line=dict(color='#FFFFFF',width=.5)),
        link=dict(source=[idx[f['source']] for f in fs],target=[idx[f['target']] for f in fs],value=v.tolist(),customdata=detail,color='rgba(55,112,164,0.42)',arrowlen=9,
                  hovertemplate='%{source.label} → %{target.label}<br>%{value:.3g} '+unit+'<br>%{customdata}<extra></extra>')))
    fig.update_layout(title=dict(text=title,x=.01),height=max(360,min(750,100+32*len(ps))),margin=dict(l=20,r=20,t=55,b=15),font=dict(size=13,color='#10283F'),paper_bgcolor='white')
    return fig
