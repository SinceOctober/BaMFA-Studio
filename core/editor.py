"""D09A: immutable Schema v2 editing operations, without an inference engine."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from . import schema as s
from .expressions import build_mass_balance_expression
from .fingerprint import refresh_result_status
from .validation import validate_project
from .compiler import compile_model
from .project_archive import build_project_archive, extract_result_bundles


def _id(prefix):
    return f'{prefix}{uuid4().hex[:16]}'


def _find(items, id):
    for x in items:
        if x.id == id:
            return x
    raise ValueError(f'Unknown ID: {id}')


def _replace(items, item):
    return tuple(item if x.id == item.id else x for x in items) if any(x.id == item.id for x in items) else (*items, item)


def _checked(p):
    if p.model_kind != s.ModelKind.BAMFA:
        raise ValueError('D09A supports mass-only BaMFA projects.')
    p = refresh_result_status(p)
    validate_project(p).raise_for_errors()
    return p


def _resolved(p):
    return p.resolved_parameters or s.ResolvedModelParameters(p.profile_id, p.profile_version, ())


def _native(p):
    if p.model_kind != s.ModelKind.BAMFA or p.profile_id != 'native-bamfa' or p.source_records or p.prior_evidence:
        raise ValueError('Topology editing is limited to native projects in D09A. Imported case topology and provenance are protected.')


def new_project(name='Untitled BaMFA project', unit='t', period='One year'):
    p = s.Project(_id('project-'), name, s.ModelKind.BAMFA, unit, period,
                  (s.Process('P0','Source'),s.Process('P1','Processing')),(),
                  resolved_parameters=s.ResolvedModelParameters('native-bamfa','1.0.0',()))
    p = add_variable(p, source='P0', target='P1', id='F0')
    p = set_prior(p,'F0',100.,30.)
    return add_observation(p, ('F0',), value=100., sd=5., label='Example input')


def add_process(p, name):
    _native(p)
    return _checked(replace(p, processes=(*p.processes,s.Process(_id('P'),name.strip()))))


def rename_process(p, id, name):
    proc = _find(p.processes,id)
    return _checked(replace(p, processes=_replace(p.processes,replace(proc,name=name.strip()))))


def _rebuild_balances(p):
    expressions = p.linear_expressions
    for c in p.constraints:
        if c.kind == s.ConstraintKind.MASS_BALANCE and c.process_id:
            e = build_mass_balance_expression(c.process_id,p.variables,expression_id=c.expression_id,unit=c.unit)
            expressions = _replace(expressions,e)
    return replace(p,linear_expressions=expressions)


def add_variable(p, *, source=None, target=None, process=None, status='latent', fixed_value=None, id=None):
    _native(p)
    if status not in ('latent','fixed','structural_zero'):
        raise ValueError('Unsupported variable status.')
    status=s.VariableStatus(status)
    if status == s.VariableStatus.STRUCTURAL_ZERO: fixed_value=0.
    if status == s.VariableStatus.LATENT: fixed_value=None
    kwargs=dict(id=id or _id('S' if process is not None else 'F'),unit=p.unit_system,status=status,fixed_value=fixed_value)
    if process is not None:
        _find(p.processes,process)
        if any(v.process_id==process and v.role==s.VariableRole.STOCK_CHANGE for v in p.variables):
            raise ValueError('A stock change already exists for this process.')
        v=s.Variable.stock_change(process_id=process,**kwargs)
    else:
        _find(p.processes,source); _find(p.processes,target)
        v=s.Variable.mass_flow(source_process_id=source,target_process_id=target,**kwargs)
    if any(x.id==v.id for x in p.variables): raise ValueError('Variable ID already exists.')
    return _checked(_rebuild_balances(replace(p,variables=(*p.variables,v))))


def remove_variable(p,id):
    _native(p); _find(p.variables,id)
    # Never delete referenced model or historical result data silently.
    balance_ids={c.expression_id for c in p.constraints if c.kind==s.ConstraintKind.MASS_BALANCE and c.process_id}
    if any(t.variable_id==id for e in p.linear_expressions if e.id not in balance_ids for t in e.terms):
        raise ValueError('Variable is used in an observation/expression. Remove that dependency first.')
    if any(id in r.variable_ids for r in p.result_manifests):
        raise ValueError('Variable belongs to a saved run. Preserve the original project and create a new project for destructive topology changes.')
    r=_resolved(p)
    return _checked(_rebuild_balances(replace(p,variables=tuple(v for v in p.variables if v.id!=id),
             resolved_parameters=replace(r,priors=tuple(x for x in r.priors if x.variable_id!=id)))))


def remove_process(p,id):
    _native(p); _find(p.processes,id)
    if any(id in (v.process_id,v.source_process_id,v.target_process_id) for v in p.variables) or any(id in g.member_process_ids for g in p.process_groups) or any(c.process_id==id for c in p.constraints):
        raise ValueError('Remove dependent variables, groups and constraints before deleting a process.')
    return _checked(replace(p,processes=tuple(x for x in p.processes if x.id!=id)))


def add_group(p,name,members):
    _native(p)
    if not members or len(set(members))!=len(members): raise ValueError('Select unique group members.')
    for id in members: _find(p.processes,id)
    return _checked(replace(p,process_groups=(*p.process_groups,s.ProcessGroup(_id('G'),name.strip(),tuple(members)))))


def set_prior(p,id,location,sd):
    v=_find(p.variables,id); r=_resolved(p)
    if v.status!=s.VariableStatus.LATENT: raise ValueError('Only latent variables have priors.')
    old=next((x for x in r.priors if x.variable_id==id),None)
    if old and old.distribution not in ('normal','truncated_normal'):
        raise ValueError('This editor supports Normal and Truncated Normal only.')
    if old and old.location==float(location) and old.scale==float(sd): return p
    if old:
        prior=replace(old,location=float(location),scale=float(sd),source='user',source_variance=None,
                      rule_id=None,metadata={**old.metadata,'manual_override':True})
    else:
        flow=v.role==s.VariableRole.FLOW
        prior=s.PriorSpecification(_id('prior-'),id,'truncated_normal' if flow else 'normal',float(location),float(sd),lower_bound=0. if flow else None,source='user')
    return _checked(replace(p,resolved_parameters=replace(r,priors=_replace(r.priors,prior))))


def _noise(id,kind,sd):
    return s.NoiseSpecification(_id('noise-'),(id,),kind,s.NoiseDistribution.FIXED,scope='fixed',fixed_sd=float(sd))


def add_observation(p,variables,*,value,sd,label,denominator=()):
    _native(p)
    ids=tuple(variables); den=tuple(denominator)
    if not ids or len(set(ids))!=len(ids) or len(set(den))!=len(den): raise ValueError('Select non-empty unique numerator terms.')
    all_vars=[_find(p.variables,x) for x in (*ids,*den)]
    if any(v.unit!=p.unit_system for v in all_vars): raise ValueError('Observation terms must share the project unit.')
    e=s.LinearExpression(_id('E'),tuple(s.LinearTerm(x) for x in ids),p.unit_system,label=label)
    exprs=(*p.linear_expressions,e); ratios=p.ratio_expressions
    if den:
        d=s.LinearExpression(_id('E'),tuple(s.LinearTerm(x) for x in den),p.unit_system)
        ratio=s.RatioExpression(_id('R'),e.id,d.id,label=label)
        exprs=(*exprs,d); ratios=(*ratios,ratio); eid=ratio.id; unit='1'; distribution='normal'
    else:
        eid=e.id; unit=p.unit_system
        distribution='truncated_normal' if all(v.role==s.VariableRole.FLOW for v in all_vars) else 'normal'
    oid=_id('O'); n=_noise(oid,'observation',sd)
    o=s.Observation(oid,eid,float(value),unit,likelihood_distribution=distribution,noise_specification_id=n.id,label=label)
    r=_resolved(p)
    return _checked(replace(p,linear_expressions=exprs,ratio_expressions=ratios,observations=(*p.observations,o),resolved_parameters=replace(r,noise_specifications=(*r.noise_specifications,n))))


def set_observation(p,id,value,status):
    o=_find(p.observations,id); status=s.ObservationStatus(status)
    value=None if status==s.ObservationStatus.MISSING else float(value)
    if status!=s.ObservationStatus.OBSERVED and any(id in m.observation_ids for m in p.result_manifests):
        raise ValueError('This observation is referenced by a saved run. Its status cannot be changed without a separate project snapshot.')
    return _checked(replace(p,observations=_replace(p.observations,replace(o,value=value,status=status))))


def set_noise(p,id,*,sd=None,alpha=None,beta=None):
    r=_resolved(p); n=_find(r.noise_specifications,id)
    if n.distribution==s.NoiseDistribution.FIXED:
        n=replace(n,fixed_sd=float(sd))
    else:
        n=replace(n,alpha=float(alpha),beta=float(beta))
    return _checked(replace(p,resolved_parameters=replace(r,noise_specifications=_replace(r.noise_specifications,n))))


def set_balance(p,process,enabled,sd):
    _native(p); _find(p.processes,process); r=_resolved(p)
    c=next((c for c in p.constraints if c.kind==s.ConstraintKind.MASS_BALANCE and c.process_id==process),None)
    if c:
        n=_find(r.noise_specifications,c.noise_specification_id)
        if n.distribution!=s.NoiseDistribution.FIXED or len(n.target_ids)!=1: raise ValueError('Shared or hierarchical noise must be edited separately.')
        n=replace(n,fixed_sd=float(sd)); c=replace(c,enabled=enabled)
        return _checked(replace(p,constraints=_replace(p.constraints,c),resolved_parameters=replace(r,noise_specifications=_replace(r.noise_specifications,n))))
    cid=_id('C'); n=_noise(cid,'constraint',sd)
    e=build_mass_balance_expression(process,p.variables,expression_id=_id('E'),unit=p.unit_system)
    c=s.PhysicalConstraint(cid,e.id,0.,p.unit_system,s.ConstraintKind.MASS_BALANCE,enabled=enabled,noise_specification_id=n.id,process_id=process)
    return _checked(replace(p,constraints=(*p.constraints,c),linear_expressions=(*p.linear_expressions,e),resolved_parameters=replace(r,noise_specifications=(*r.noise_specifications,n))))


def save_edited_project(p, loaded=None):
    """Preserve verified historical bundles from the archive originally opened."""
    if not p.result_manifests: return build_project_archive(p)
    if loaded is None: raise ValueError('Saved runs require their original verified result archive.')
    with TemporaryDirectory(prefix='bamfa-editor-') as directory:
        extract_result_bundles(loaded,directory)
        return build_project_archive(p,result_directories={r.id:Path(directory)/'results'/r.id for r in p.result_manifests})


def validate_model(p):
    """No sampler or PyMC import. Return exact compiler plan or validation report."""
    from .validation import validate_for_inference
    report=validate_for_inference(p)
    return report, compile_model(p) if report.is_valid else None


def remove_observation(p,id):
    _native(p); _find(p.observations,id)
    if any(id in m.observation_ids for m in p.result_manifests):
        raise ValueError('Observation belongs to a saved run; preserve the existing project.')
    r=_resolved(p)
    noises=[]
    for n in r.noise_specifications:
        if n.target_kind=='observation' and id in n.target_ids:
            targets=tuple(x for x in n.target_ids if x!=id)
            if targets: noises.append(replace(n,target_ids=targets))
        else: noises.append(n)
    # Remove only orphan expressions belonging to this observation; preserve unrelated definitions.
    observations=tuple(o for o in p.observations if o.id!=id)
    used={o.expression_id for o in observations}|{c.expression_id for c in p.constraints}|{v.expression_id for v in p.variables if v.expression_id}
    removed_id=_find(p.observations,id).expression_id
    dropped=set()
    if removed_id not in used:
        dropped.add(removed_id)
        for ratio in p.ratio_expressions:
            if ratio.id==removed_id: dropped.update((ratio.numerator_expression_id,ratio.denominator_expression_id))
    ratios=tuple(ratio for ratio in p.ratio_expressions if ratio.id not in dropped)
    for ratio in ratios: used.update((ratio.numerator_expression_id,ratio.denominator_expression_id))
    dropped-=used
    return _checked(replace(p,observations=observations,ratio_expressions=ratios,
                            linear_expressions=tuple(e for e in p.linear_expressions if e.id not in dropped),
                            resolved_parameters=replace(r,noise_specifications=tuple(noises))))


CONSTRUCTION_FILES = ('Aggregate_Stock_Simple_V8.txt','Aggregate_Flow_Simple_V8.txt','Aggregate_Stock_Prior_Simple_V8.txt','Aggregate_Flow_Prior_Simple_V8.txt','Aggregate_Flow_Ratio.txt')
AUXILIARY = 'Aggregate_Other_Flow_Simple_V8.txt'

def import_case_files(case, files, *, unit, noise_mode='fixed', ratios_enabled=None):
    """Import explicitly selected file bytes with exact names, no archive extraction."""
    from .legacy_import import import_aluminium, import_wood, AL_FILES
    from .construction_import import import_construction
    from .project_archive import MAX_ARCHIVE_BYTES
    if case not in ('Aluminium','Wood','Construction'): raise ValueError('Unknown case.')
    if not unit.strip(): raise ValueError('Specify the computational mass unit.')
    if not files or sum(len(x) for x in files.values())>MAX_ARCHIVE_BYTES: raise ValueError('Select input files totalling no more than 100 MB.')
    if ratios_enabled is None: ratios_enabled=case!='Aluminium'
    with TemporaryDirectory(prefix='bamfa-import-') as tmp:
        root=Path(tmp)
        if case=='Wood':
            if len(files)!=1: raise ValueError('Select one Wood workbook.')
            name=next(iter(files))
            if Path(name).name!=name or '\\' in name or Path(name).suffix.lower() not in ('.xlsx','.xlsm'):
                raise ValueError('Invalid Wood workbook filename.')
            path=root/name; path.write_bytes(files[name])
            return import_wood(path,model_unit=unit.strip(),noise_mode=noise_mode,ratios_enabled=ratios_enabled)
        required=set(AL_FILES.values() if case=='Aluminium' else CONSTRUCTION_FILES)
        allowed=required|({AUXILIARY} if case=='Construction' else set())
        if not required.issubset(files) or not set(files).issubset(allowed):
            raise ValueError('Select exactly the required named input files (and optional Construction auxiliary table).')
        for name,payload in files.items(): (root/name).write_bytes(payload)
        importer=import_aluminium if case=='Aluminium' else import_construction
        return importer(root,model_unit=unit.strip(),noise_mode=noise_mode,ratios_enabled=ratios_enabled)
