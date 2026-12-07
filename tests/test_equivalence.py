"""D06 checks: synthetic reference port; real cases are opt-in private replay."""
import math
import os
import unittest
import numpy as np
from core.equivalence import reference_graph, reference_factors, reference_point, points, block_ids, predictive_report, empirical_hdi, compare_summary
from core.pymc_backend import build_pymc_model
from core.compiler import compile_model
from core.logp_check import compare_factors
from core.schema import NoiseDistribution
from dataclasses import replace
from test_pymc_backend import example


def setup(ratios=True,hierarchical=False):
    # Synthetic version of reference rules. No private case data.
    p=example(ratios,hierarchical)
    vs=tuple(v for v in p.variables if v.id!='K')
    es=tuple(replace(e,terms=tuple(t for t in e.terms if t.variable_id!='K')) for e in p.linear_expressions)
    # Remove upper bound for legacy flow family and use case SD rules.
    rp=p.resolved_parameters
    priors=tuple(replace(x,upper_bound=None) for x in rp.priors)
    scales={'NO':.5,'NR':.05,'NB':.05}
    noises=tuple(replace(n,beta=3*scales[n.id]) if hierarchical else replace(n,fixed_sd=scales[n.id]) for n in rp.noise_specifications)
    p=replace(p,variables=vs,linear_expressions=es,resolved_parameters=replace(rp,priors=priors,noise_specifications=noises))
    # Reference requires stock likelihood. Add a signed-stock observation.
    from core.schema import LinearExpression, LinearTerm, Observation, NoiseSpecification
    e=LinearExpression('ES',(LinearTerm('S'),),'t')
    o=Observation('OS','ES',-1.,'t',noise_specification_id='NS')
    n=NoiseSpecification('NS',('OS',),'observation',NoiseDistribution.INVERSE_GAMMA,scope='per_observation',alpha=4.,beta=.3) if hierarchical else NoiseSpecification('NS',('OS',),'observation',NoiseDistribution.FIXED,scope='per_observation',fixed_sd=.1)
    p=replace(p,linear_expressions=p.linear_expressions+(e,),observations=(o,)+p.observations,resolved_parameters=replace(p.resolved_parameters,noise_specifications=p.resolved_parameters.noise_specifications+(n,)))
    c=compile_model(p,include_disabled_ratios=True)
    ref=dict(active=np.array([0,46,47]),prior_location=np.array([0.,2.,1.]),prior_variance=np.array([4.,1.,.25]),X=np.array([[1.,0.,0.],[0.,1.,0.],[0.,1.,1.],[1.,-1.,-1.]]),y=np.array([-1.,5.,0.,0.]),stock_rows=np.array([0]),flow_rows=np.array([1]),balance_rows=np.array([2,3]),ratio_top=np.array([[0.,0.,1.]]),ratio_bottom=np.array([[0.,1.,0.]]),ratio=np.array([.5]))
    return p,c,ref


class EquivalenceContractTests(unittest.TestCase):
    def test_reference_probes_are_deterministic_and_interior(self):
        _,_,ref=setup()
        a=list(points('aluminium',ref,5)); b=list(points('aluminium',ref,5))
        for (v,s),(w,t) in zip(a,b):
            np.testing.assert_array_equal(v,w); self.assertEqual(s,t); self.assertTrue((v[1:]>0).all())

    def test_posterior_mean_screen_distinguishes_shift(self):
        rng=np.random.default_rng(2026)
        x=rng.normal(size=(4,2000)); y=rng.normal(size=(4,2000))
        rows=compare_summary({'same':x,'shifted':x},{'same':y,'shifted':y+2.})
        self.assertEqual(rows[0]['verdict'],'within_mean_margin')
        self.assertEqual(rows[1]['verdict'],'outside_mean_margin')
        self.assertAlmostEqual(empirical_hdi([0.,1.,2.,3.,100.],.6)[0],0.)

    def test_reference_id_alignment(self):
        _,c,_=setup()
        self.assertEqual(block_ids(('stocks','prior',[0]),c),['S'])
        self.assertEqual(block_ids(('sd_balance','noise',[2]),c),['NB'])
        self.assertEqual(block_ids(('obs_ratio','likelihood_ratio',[0]),c),['OR'])

    def test_predictive_report_reproducible_and_rows_aligned(self):
        _,c,ref=setup()
        x=np.broadcast_to(np.array([-1.,3.,1.5]),(2,12,3))
        a=predictive_report(ref,c,x,x,{}, {},'aluminium','fixed',True,13)
        b=predictive_report(ref,c,x,x,{}, {},'aluminium','fixed',True,13)
        self.assertEqual(a,b); self.assertEqual(len(a),5)
        self.assertEqual([r['id'] for r in a],['OS','O','C0','C1','OR'])


class ActualReferenceGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try: import pymc
        except Exception as exc:
            if os.environ.get('BAMFA_REQUIRE_PYMC')=='1': raise
            raise unittest.SkipTest(f'PyMC unavailable: {exc}') from exc

    def test_independent_reference_graph_and_jacobian(self):
        for hierarchical in (False,True):
            for ratios in (False,True):
                p,c,ref=setup(ratios,hierarchical)
                mode='hierarchical' if hierarchical else 'fixed'
                a=build_pymc_model(p,transformed=False)
                model,blocks=reference_graph('aluminium',ref,mode,ratios,transformed=False)
                vals={'S':-1.,'F':3.,'G':1.5}
                noise=({'NO':.6,'NS':.12,'NB':.07,**({'NR':.06} if ratios else {})} if hierarchical else {})
                f=a.compile_physical_logp()(vals,noise)
                g=reference_factors(model,blocks,c)(vals,noise)
                compare_factors(f,g)
                m,b=reference_graph('aluminium',ref,mode,ratios)
                point=reference_point(m,b,c,vals,noise,transformed=True)
                jac=math.log(3.)+math.log(1.5)+sum(math.log(x) for x in noise.values())
                self.assertAlmostEqual(float(m.compile_logp(jacobian=True)(point)),sum(g.values())+jac,places=6)
