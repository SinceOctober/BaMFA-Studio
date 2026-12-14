"""Original synthetic aluminium cycle for teaching BaMFA, not empirical data."""
from uuid import uuid4
from . import schema as s
from .expressions import build_mass_balance_expression
from .fingerprint import refresh_result_status

NAMES = ('Primary aluminium supply', 'Imported aluminium', 'Casting',
         'Fabrication', 'In-use products', 'Collection', 'Sorting',
         'Remelting', 'Exports', 'Disposal / losses')
# source, target, balanced synthetic reference, independent illustrative prior location
FLOWS = (
    (0,2,60,55), (1,2,10,15), (2,3,100,90), (2,7,8,10),
    (2,9,2,4), (3,4,75,70), (3,7,15,12), (3,8,8,10),
    (3,9,2,4), (4,5,60,50), (4,9,5,8), (5,6,50,45),
    (5,8,5,8), (5,9,5,6), (6,7,35,30), (6,8,10,12),
    (6,9,5,7), (7,2,40,35), (7,8,15,12), (7,9,3,5),
)
# Synthetic measurement values deliberately differ from reference quantities.
MEASUREMENTS = ((0,62,4), (1,9,2), (5,77,5), (9,58,5), (14,36,4), (17,38,4))
UNIT = 'kt Al'
PERIOD = 'year'


def reference_point():
    """Synthetic truth for educational comparison, never an observation vector."""
    return {**{f'F{i:02d}': float(row[2]) for i,row in enumerate(FLOWS)}, 'S04': 10.}


def aluminium_demo():
    """Return a fresh native mass-only project with stable quantity IDs."""
    processes = tuple(s.Process(f'P{i}', name) for i,name in enumerate(NAMES))
    variables = tuple(s.Variable.mass_flow(id=f'F{i:02d}', source_process_id=f'P{a}',
        target_process_id=f'P{b}', unit=UNIT, material='Aluminium')
        for i,(a,b,_,_) in enumerate(FLOWS)) + (s.Variable.stock_change(id='S04',process_id='P4',unit=UNIT),)
    priors = tuple(s.PriorSpecification(f'prior-F{i:02d}', f'F{i:02d}', 'truncated_normal',
        float(loc), max(3., .5*loc), lower_bound=0., source='synthetic teaching example')
        for i,(_,_,_,loc) in enumerate(FLOWS)) + (s.PriorSpecification('prior-S04','S04','normal',0.,15.,source='synthetic teaching example'),)
    expressions, observations, constraints, noise = [], [], [], []
    for i,value,sd in MEASUREMENTS:
        oid=f'O{i:02d}'; eid=f'E-{oid}'; nid=f'N-{oid}'; fid=f'F{i:02d}'
        expressions.append(s.LinearExpression(eid,(s.LinearTerm(fid),),UNIT))
        observations.append(s.Observation(oid,eid,float(value),UNIT,likelihood_distribution='truncated_normal',noise_specification_id=nid,label=f'Synthetic measurement of {fid}'))
        noise.append(s.NoiseSpecification(nid,(oid,),'observation',s.NoiseDistribution.FIXED,scope='fixed',fixed_sd=float(sd)))
    for i in range(2,8):
        cid=f'MB{i}'; eid=f'E-{cid}'; nid=f'N-{cid}'
        expressions.append(build_mass_balance_expression(f'P{i}',variables,expression_id=eid,unit=UNIT))
        constraints.append(s.PhysicalConstraint(cid,eid,0.,UNIT,s.ConstraintKind.MASS_BALANCE,noise_specification_id=nid,process_id=f'P{i}'))
        noise.append(s.NoiseSpecification(nid,(cid,),'constraint',s.NoiseDistribution.FIXED,scope='fixed',fixed_sd=2.))
    project=s.Project('demo-'+uuid4().hex, 'Illustrative aluminium cycle (synthetic)',s.ModelKind.BAMFA,UNIT,PERIOD,processes,variables,
        linear_expressions=tuple(expressions),observations=tuple(observations),constraints=tuple(constraints),
        resolved_parameters=s.ResolvedModelParameters('native-bamfa','1.0.0',priors,tuple(noise)),
        materials=('Aluminium',),metadata={'example_id':'synthetic-aluminium-cycle-v1','data_origin':'Original illustrative data; not empirical or copied from a published case.'})
    return refresh_result_status(project)
