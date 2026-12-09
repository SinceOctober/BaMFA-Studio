"""Read the audited Aluminium TXT and Global Wood Excel reference formats.

Compatibility mode reproduces legacy structural exclusions and row ordering.
It is not a general-purpose parser for arbitrary new scientific models.
"""
from collections import defaultdict
from dataclasses import replace
import csv
from hashlib import sha256
from math import isfinite, log10, sqrt
from pathlib import Path
from statistics import mean
from .schema import *
from .expressions import build_mass_balance_expression
from .profiles import get_profile
from .validation import validate_for_inference

AL_FILES = dict(zip(('stock','flow','stock_prior','flow_prior','ratio'),
    ('aluminiumstock.txt','aluminiumflow.txt','aluminiumstocksprior.txt','aluminiumflowsprior.txt','aluminiumratio.txt')))
WOOD_SHEETS = dict(zip(AL_FILES,('changesinstocks-input','flows-input','changesinstocks-prior-input','flows-prior-input','ratios-input')))


def _clean(v):
    if v is None or (isinstance(v, str) and v.strip().lower() in ('','nan')):
        return None
    if isinstance(v,float) and not isfinite(v):
        raise ValueError('Non-finite cell value.')
    return v.strip() if isinstance(v,str) else v


def _records(kind, filename, digest, pairs, sheet=None):
    out=[]
    for row, values in pairs:
        if not any(_clean(v) is not None for v in values.values()):
            continue
        out.append(SourceRecord(f'{kind}:{len(out)+1}',filename,digest,sheet,row,raw_values={k:_clean(v) for k,v in values.items()}))
    return out


def _txt(path, kind):
    data=path.read_bytes()
    # The audited sources are simple comma-separated files; comments occupy
    # full lines or end a record. Physical line numbers remain traceable.
    lines=[(i,l.split('#',1)[0]) for i,l in enumerate(data.decode('utf-8-sig').splitlines(),1)]
    lines=[(i,l) for i,l in lines if l.strip()]
    if not lines: raise ValueError(f'{path.name}: empty table.')
    header=next(csv.reader([lines[0][1]]))
    if len(set(header))!=len(header): raise ValueError(f'{path.name}: duplicate header.')
    pairs=[]
    for i,l in lines[1:]:
        cells=next(csv.reader([l]))
        if len(cells)!=len(header): raise ValueError(f'{path.name}:{i}: incorrect column count.')
        pairs.append((i,dict(zip(header,cells))))
    return _records(kind,path.name,sha256(data).hexdigest(),pairs)


def import_aluminium(data_dir, *, model_unit, noise_mode='fixed', ratios_enabled=False):
    """Original five TXT files; explicitly supply their computational mass unit."""
    path=Path(data_dir)
    tables={k:_txt(path/f,k) for k,f in AL_FILES.items()}
    profile='aluminium-elementtracker-archive' if ratios_enabled else 'aluminium-wang-archive'
    return _build(tables,profile,model_unit,noise_mode,ratios_enabled, 'Aluminium reference', '2009','Global', 'aluminium')


def import_wood(workbook, *, model_unit, noise_mode='fixed', ratios_enabled=True):
    """Five cached input sheets, without executing macros or recalculating formulas."""
    from openpyxl import load_workbook
    path=Path(workbook); digest=sha256(path.read_bytes()).hexdigest()
    wb=load_workbook(path,read_only=True,data_only=True)
    formulas=load_workbook(path,read_only=True,data_only=False)
    try:
        tables={}
        for k,sheet in WOOD_SHEETS.items():
            rows=iter(wb[sheet].values); header=list(next(rows))
            if None in header or len(set(header))!=len(header): raise ValueError(f'{sheet}: invalid header.')
            # Check the selected sheets only; workbook helper macros/formulas are not run.
            pairs=[]
            raw_rows=iter(formulas[sheet].iter_rows()); next(raw_rows)
            for i,(row,raw) in enumerate(zip(rows,raw_rows,strict=True),2):
                if any(cell.data_type=='f' and value is None for cell,value in zip(raw,row,strict=True)):
                    raise ValueError(f'{sheet}:{i}: formula has no cached value; recalculate and save the workbook first.')
                pairs.append((i,dict(zip(header,row))))
            tables[k]=_records(k,path.name,digest,pairs,sheet)
    finally:
        wb.close(); formulas.close()
    return _build(tables,'wood-elementtracker-archive',model_unit,noise_mode,ratios_enabled,'Global Wood reference','2021','Global','wood')


def _build(tables,profile_id,unit,noise_mode,ratios_enabled,name,period,location,case):
    if not isinstance(unit,str) or not unit.strip(): raise ValueError('Specify the computational mass unit.')
    if noise_mode not in ('fixed','hierarchical'): raise ValueError('Choose fixed or hierarchical noise.')
    profile=get_profile(profile_id); rule=profile.prior_rule
    def integer(x):
        n=float(x)
        if not isfinite(n) or not n.is_integer() or n<0: raise ValueError(f'Invalid process identifier: {x!r}')
        return int(n)
    def number(x):
        if x is None: return None
        v=float(x)
        if not isfinite(v): raise ValueError(f'Invalid quantity {x!r}')
        return v
    def flag(d,key,default=None):
        n=integer(d[key] if key in d else default)
        if n not in (0,1): raise ValueError(f'Invalid parent flag {key}: {n}')
        return bool(n)
    stock=tables['stock']; flows=tables['flow']; ratios=tables['ratio']
    for kind, records in tables.items():
        for r in records:
            d=r.raw_values
            if kind!='ratio' and (str(d.get('time')) != period or d.get('location') != location):
                raise ValueError(f'{r.id}: expected {location}, {period}. Other periods/regions need an explicit adapter.')
            if any(d.get(key) is not None for key in ('prior_sd','ratio_sd')):
                raise ValueError(f'{r.id}: individual SD fields require a separate profile; not silently ignored.')
    atomic={}
    for r in stock:
        d=r.raw_values
        if not flag(d,'ParentProcess'):
            i=integer(d['Processnumber'])
            if i in atomic: raise ValueError(f'Duplicate child process {i}.')
            atomic[i]=Process(f'P{i:03d}',str(d['Process']),i,{'source_record_id':r.id})
    m=len(atomic)
    if not m or set(atomic)!=set(range(m)): raise ValueError('Child IDs must be consecutive from zero.')
    def members(x):
        ids=tuple(sorted({integer(v) for v in str(x).split('-')}))
        if not ids or any(i not in atomic for i in ids): raise ValueError(f'Unknown child membership {x!r}.')
        return ids
    groups={}; group_refs=defaultdict(list)
    def group(label,ids,r,original=None):
        key=(str(label),ids)
        if key not in groups: groups[key]=f'G{len(groups):03d}'
        group_refs[key].append((r.id,original))
    def flow_indices(a,b): return tuple(m+i*m+j for i in a for j in b)
    def indices(r,kind):
        d=r.raw_values
        if kind=='stock':
            par=flag(d,'ParentProcess',0); i=integer(d['Processnumber'])
            ids=members(d['Subprocessnumbers']) if par else members(i)
            if par: group(d['Process'],ids,r,i)
            return ids,int(par)
        a=flag(d,'ParentProcessFlowfrom',0); b=flag(d,'ParentProcessFlowto',0)
        i=integer(d['Flownumberfrom']); j=integer(d['Flownumberto'])
        aa=members(d['Subprocessnumbersfrom']) if a else members(i)
        bb=members(d['Subprocessnumbersto']) if b else members(j)
        if a: group(d['From'],aa,r,i)
        if b: group(d['to'],bb,r,j)
        return flow_indices(aa,bb), (1 if b else 0)+(2 if a else 0)
    rows=[]; candidates=set(); zeros=set(); references=defaultdict(set); direct=set()
    for kind,records in [('stock',stock),('flow',flows)]:
        for r in records:
            ix,agg=indices(r,kind); q=number(r.raw_values['quantity'])
            if not agg:
                if ix[0] in direct: raise ValueError(f'{r.id}: duplicate direct input for index {ix[0]}.')
                direct.add(ix[0])
            if kind=='flow' and q is not None and q<0: raise ValueError(f'{r.id}: negative flow.')
            rows.append((r,kind,ix,agg,q)); candidates.update(ix)
            for i in ix: references[i].add(r.id)
            if q==0: zeros.update(ix)
    ratio_defs=[]
    for r in ratios:
        d=r.raw_values; terms=[]
        for part in ('top','bottom'):
            a=members(d[f'Processnumbersfrom{part}']); b=members(d[f'Processnumbersto{part}'])
            if len(a)>1: group(d[f'From_{part}'],a,r)
            if len(b)>1: group(d[f'To_{part}'],b,r)
            ix=flow_indices(a,b); terms.append(ix)
            for i in ix: references[i].add(r.id)
        q=number(d['ratio']); ratio_defs.append((r,*terms,q))
    base=set(candidates)
    for _,a,b,_ in ratio_defs: candidates.update(a); candidates.update(b)
    active=candidates-zeros
    def vid(i):
        return f'S{i:03d}' if i<m else f'F{(i-m)//m:03d}_{(i-m)%m:03d}'
    variables=[]
    for i in sorted(candidates):
        extra=dict(status=VariableStatus.STRUCTURAL_ZERO if i in zeros else VariableStatus.LATENT,fixed_value=0.0 if i in zeros else None,source_references=tuple(sorted(references[i])),metadata={'legacy_index':i})
        if i<m: v=Variable.stock_change(id=vid(i),process_id=atomic[i].id,unit=unit,**extra)
        else: v=Variable.mass_flow(id=vid(i),source_process_id=atomic[(i-m)//m].id,target_process_id=atomic[(i-m)%m].id,unit=unit,**extra)
        variables.append(v)
    exprs=[]; ratio_exprs=[]; observations=[]; constraints=[]; noises=[]; evidence=[]
    def expr(id,ix,r=None):
        e=LinearExpression(id,tuple(LinearTerm(vid(i)) for i in sorted(set(ix)&active)),unit,source_references=(r.id,) if r else ())
        exprs.append(e); return e
    def noise(id,target,kind,sd,noise_rule):
        if noise_mode=='hierarchical' and noise_rule.mode=='hierarchical':
            n=NoiseSpecification(id,tuple(target),kind,NoiseDistribution.INVERSE_GAMMA,scope=noise_rule.scope,alpha=noise_rule.alpha,beta=noise_rule.beta_multiplier*sd)
        else: n=NoiseSpecification(id,tuple(target),kind,NoiseDistribution.FIXED,scope='fixed',fixed_sd=sd)
        noises.append(n); return id
    # Reference ordering: direct stock, direct flow, parent stock,
    # child-to-parent, parent-to-child, parent-to-parent.
    def order(row):
        _,k,_,a,_=row
        return (0 if k=='stock' else 1) if not a else (2 if k=='stock' else 2+a)
    for r,k,ix,a,q in sorted(rows,key=order):
        e=expr(f'expr:{r.id}',ix,r)
        status=ObservationStatus.MISSING if q is None else ObservationStatus.DISABLED if q==0 else ObservationStatus.OBSERVED
        nid=None
        if status==ObservationStatus.OBSERVED:
            nr=profile.observation_noise; nid=noise('noise:'+r.id,(r.id,),'observation',max(abs(q)/10,nr.minimum_sd),nr)
        observations.append(Observation(r.id,e.id,q,unit,status,'normal' if k=='stock' else 'truncated_normal',nid,r.id,metadata={'legacy_kind':k,'structural_exclusion':q==0}))
    for r,a,b,q in ratio_defs:
        n=expr('num:'+r.id,a,r); d=expr('den:'+r.id,b,r)
        ratio_exprs.append(RatioExpression('expr:'+r.id,n.id,d.id,source_references=(r.id,)))
        if q is None or q<0: raise ValueError(f'{r.id}: missing or negative ratio.')
        status=ObservationStatus.OBSERVED if ratios_enabled else ObservationStatus.DISABLED
        nr=profile.ratio_noise
        nid=noise('noise:'+r.id,(r.id,),'observation',max(nr.relative_sd*q,nr.minimum_sd),nr) if ratios_enabled else None
        observations.append(Observation(r.id,'expr:'+r.id,q,'1',status,'normal',nid,r.id))
    nr=profile.balance_noise; ids=tuple(f'constraint:{i}' for i in range(m))
    # One shared random SD for Aluminium; fixed common SD otherwise.
    nid=noise('noise:balance',ids,'constraint',nr.fixed_sd,nr)
    for i,id in enumerate(ids):
        e=build_mass_balance_expression(atomic[i].id,(v for v in variables if v.status==VariableStatus.LATENT),expression_id=f'balance:{i}',unit=unit)
        exprs.append(e); constraints.append(PhysicalConstraint(id,e.id,0.0,unit,ConstraintKind.MASS_BALANCE,noise_specification_id=nid,process_id=atomic[i].id))
    prior_rows=[]
    for k in ('stock','flow'):
        for r in tables[k+'_prior']:
            ix,a=indices(r,k); q=number(r.raw_values.get('quantity')); var=number(r.raw_values.get('priorvar'))
            if case=='aluminium' and (a or q is None or var is not None): raise ValueError(f'{r.id}: unsupported Aluminium prior input.')
            if var is not None and var<=0: raise ValueError(f'{r.id}: variance must be positive.')
            prior_rows.append((r,k,ix,a,q,var))
    if case=='wood':
        eligible=[q for _,k,_,a,q,_ in prior_rows if k=='flow' and not a and q is not None]
        d=mean(eligible) if eligible else 1.0
        if d<=0: d=1.0
    else: d=1.0
    params={i:((0.0 if case=='wood' and i<m else d),max(100*d*d,0.01),'default',None) for i in active}
    def rounded(q): return 0.0 if q==0 else (1 if q>0 else -1)*10**round(log10(abs(q))-log10(5.5)+0.5)
    if rule.observation_seeded:
        for r,k,ix,a,q in rows:
            if not a and q not in (None,0) and ix[0] in active:
                loc=rounded(q); params[ix[0]]=(loc,max(40*loc*loc,0.01),'observation',r.id)
    last={ix[0]:r.id for r,k,ix,a,q,var in prior_rows if not a and ix[0] in active}
    for r,k,ix,a,q,var in prior_rows:
        i=ix[0]; used=not a and i in active
        disp=PriorDisposition.USED if used and last[i]==r.id else PriorDisposition.OVERRIDDEN if used else PriorDisposition.IGNORED if a else PriorDisposition.INACTIVE
        target={'target_variable_id':vid(i)} if not a and i in candidates else {'target_expression_id':expr('prior_expr:'+r.id,ix,r).id}
        evidence.append(PriorEvidence('evidence:'+r.id,r.id,disp,quantity=q,variance=var,reason='Legacy profile uses child priors only' if a else None,**target))
        if not used: continue
        if case=='aluminium':
            loc=rounded(q); v=max(40*loc*loc,0.01)
            if k=='flow' and q==0: loc,v=0.01,0.01
        else:
            x=(d if k=='flow' else 0.0) if q is None else q
            loc=0.001 if k=='flow' and x==0 else x
            scale=d if q is None else x
            v=var if var is not None else 0.001 if k=='flow' and x==0 else max(42*scale*scale,0.01)
        params[i]=(loc,v,'explicit',r.id)
    priors=[]
    for i in sorted(active):
        loc,v,origin,rid=params[i]
        priors.append(PriorSpecification('prior:'+vid(i),vid(i),'normal' if i<m else 'truncated_normal',loc,sqrt(v),lower_bound=None if i<m else 0.0,source=origin,source_record_ids=(rid,) if rid else (),profile_id=profile.id,profile_version=profile.version,source_variance=v))
    sources=tuple(r for rs in tables.values() for r in rs)
    pg=tuple(ProcessGroup(gid,k[0],tuple(atomic[i].id for i in k[1]),tuple(sorted({r for r,_ in group_refs[k]})),{'legacy_references':[list(ref) for ref in group_refs[k]]}) for k,gid in groups.items())
    resolved=ResolvedModelParameters(profile.id,profile.version,tuple(priors),tuple(noises),compiler_version='d05a',source_hashes={r.source_file:r.source_sha256 for r in sources},metadata={'noise_mode':noise_mode})
    project=Project(case,name,ModelKind.BAMFA,unit,period,tuple(atomic[i] for i in range(m)),tuple(variables),pg,tuple(exprs),tuple(ratio_exprs),tuple(observations),tuple(constraints),sources,tuple(evidence),resolved,profile_id=profile.id,profile_version=profile.version,location=location,metadata={'legacy_compatibility':True,'ratio_new_active_indices':sorted(active-base),'ratio_likelihood_enabled':ratios_enabled,'noise_mode':noise_mode,'unit_conversion_applied':False,'parent_zero_policy':'legacy_expand_structural_exclusions','display_unit_conversion':'not configured'})
    validate_for_inference(project).raise_for_errors()
    return project
