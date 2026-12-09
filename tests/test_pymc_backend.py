"""Synthetic tests. CI requires the actual pinned PyMC backend, never a mock."""
import math
import os
import unittest
from dataclasses import replace
from core.schema import (
    Process, Variable, VariableStatus, LinearTerm, LinearExpression,
    RatioExpression, Observation, ObservationStatus, PhysicalConstraint,
    ConstraintKind, NoiseSpecification, NoiseDistribution, PriorSpecification,
    ResolvedModelParameters, Project, ModelKind, SamplingConfig,
)
from core.compiler import compile_model
from core.pymc_backend import build_pymc_model, sample_model, _check_supported
from core.logp_check import plan_logp, compare_factors


def example(ratios=True, hierarchical=True):
    ps=(Process('P0','Source'),Process('P1','Target'))
    vs=(Variable.stock_change(id='S',process_id='P1',unit='t'),
        Variable.mass_flow(id='F',source_process_id='P0',target_process_id='P1',unit='t'),
        Variable.mass_flow(id='G',source_process_id='P0',target_process_id='P1',unit='t'),
        Variable.mass_flow(id='K',source_process_id='P0',target_process_id='P1',unit='t',status=VariableStatus.FIXED,fixed_value=2.))
    es=(LinearExpression('E',(LinearTerm('F'),LinearTerm('K')),'t'),
        LinearExpression('D',(LinearTerm('F'),),'t'),
        LinearExpression('N',(LinearTerm('G'),),'t'),
        LinearExpression('B0',(LinearTerm('F'),LinearTerm('G'),LinearTerm('K')),'t'),
        LinearExpression('B1',(LinearTerm('S'),LinearTerm('F',-1.),LinearTerm('G',-1.),LinearTerm('K',-1.)),'t'))
    rs=(RatioExpression('R','N','D'),)
    obs=(Observation('O','E',5.,'t',likelihood_distribution='truncated_normal',noise_specification_id='NO'),
         Observation('OR','R',.5,'1',status=ObservationStatus.OBSERVED if ratios else ObservationStatus.DISABLED,noise_specification_id='NR'))
    cs=(PhysicalConstraint('C0','B0',0.,'t',ConstraintKind.MASS_BALANCE,noise_specification_id='NB',process_id='P0'),
        PhysicalConstraint('C1','B1',0.,'t',ConstraintKind.MASS_BALANCE,noise_specification_id='NB',process_id='P1'))
    priors=(PriorSpecification('PS','S', 'normal',0.,2.),
            PriorSpecification('PF','F','truncated_normal',2.,1.,lower_bound=0.),
            PriorSpecification('PG','G','truncated_normal',1.,.5,lower_bound=0.,upper_bound=5.))
    def noise(i,targets,kind,sd,scope):
        return (NoiseSpecification(i,targets,kind,NoiseDistribution.INVERSE_GAMMA,scope=scope,alpha=4.,beta=3*sd)
                if hierarchical else NoiseSpecification(i,targets,kind,NoiseDistribution.FIXED,scope=scope,fixed_sd=sd))
    ns=(noise('NO',('O',),'observation',1.,'per_observation'),
        noise('NR',('OR',),'observation',.1,'per_observation'),
        noise('NB',('C0','C1'),'constraint',2.,'shared'))
    return Project('example','Example',ModelKind.BAMFA,'t','2026',ps,vs,
                   linear_expressions=es,ratio_expressions=rs,observations=obs,constraints=cs,
                   resolved_parameters=ResolvedModelParameters('native-bamfa','1.0.0',priors,ns))


class BackendContractTests(unittest.TestCase):
    def test_unimplemented_prior_fails_before_backend_import(self):
        p=example(); rp=p.resolved_parameters
        ps=list(rp.priors); ps[1]=replace(ps[1],distribution='lognormal',lower_bound=None)
        p=replace(p,resolved_parameters=replace(rp,priors=tuple(ps)))
        with self.assertRaisesRegex(NotImplementedError,'lognormal'): build_pymc_model(p)

    def test_disabled_noise_not_in_density(self):
        p=compile_model(example(ratios=False)); _check_supported(example(ratios=False),p)
        f=plan_logp(p,{'S':-1.,'F':3.,'G':1.5},{'NO':1.,'NB':2.})
        self.assertNotIn(('noise','NR'),f)
        self.assertEqual(sum(k[0]=='noise' for k in f),2)
        self.assertEqual(sum(k[0]=='likelihood' for k in f),3)

    def test_truncation_normalisation_and_offsets(self):
        from scipy.stats import truncnorm
        p=compile_model(example(hierarchical=False))
        f=plan_logp(p,{'S':-1.,'F':3.,'G':1.5},{})
        self.assertAlmostEqual(f['likelihood','O'],truncnorm.logpdf(5.,-5.,math.inf,loc=5.,scale=1.))
        self.assertAlmostEqual(f['prior','G'],truncnorm.logpdf(1.5,-2.,8.,loc=1.,scale=.5))
        self.assertAlmostEqual(f['domain','ratio_domain'],0.)

    def test_invalid_ratio_domain_has_zero_probability(self):
        p=compile_model(example(hierarchical=False))
        f=plan_logp(p,{'S':-1.,'F':0.,'G':1.5},{})
        self.assertEqual(f['domain','ratio_domain'],-math.inf)


class ActualPyMCBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import pymc
        except Exception as exc:
            if os.environ.get('BAMFA_REQUIRE_PYMC')=='1': raise
            raise unittest.SkipTest(f'PyMC unavailable: {type(exc).__name__}: {exc}') from exc

    def test_factor_logp_fixed_and_hierarchical(self):
        for ratios in (False,True):
            for hierarchical in (False,True):
                with self.subTest(ratios=ratios,hierarchical=hierarchical):
                    b=build_pymc_model(example(ratios,hierarchical),transformed=False)
                    fun=b.compile_physical_logp()
                    noise=({'NO':1.1,'NB':2.1,**({'NR':.12} if ratios else {})} if hierarchical else {})
                    for f in (2.2,3.1):
                        values={'S':-1.,'F':f,'G':1.5}
                        actual=fun(values,noise)
                        compare_factors(actual,plan_logp(b.plan,values,noise))
                        if hierarchical:
                            self.assertEqual(sum(k==('noise','NB') for k in actual),1)
                        if not ratios: self.assertNotIn(('noise','NR'),actual)

    def test_zero_denominator_is_rejected_in_graph(self):
        b=build_pymc_model(example(hierarchical=False),transformed=False)
        f=b.compile_physical_logp()({'S':0.,'F':0.,'G':1.},{})
        self.assertEqual(f['domain','ratio_domain'],-math.inf)

    def test_transformed_model_and_short_nuts_smoke(self):
        if os.environ.get('BAMFA_RUN_SAMPLER_SMOKE') != '1':
            self.skipTest('Opt-in only: set BAMFA_RUN_SAMPLER_SMOKE=1 to execute NUTS.')
        # A fixed-noise, linear synthetic model is sufficient for an API smoke test.
        b=build_pymc_model(example(ratios=False,hierarchical=False))
        self.assertTrue(math.isfinite(float(b.model.compile_logp()(b.model.initial_point()))))
        cfg=SamplingConfig('smoke',chains=1,draws_per_chain=10,tune_per_chain=10,cores=1,seed=13,max_treedepth=6)
        trace=sample_model(b,cfg,progressbar=False)
        self.assertEqual(trace.posterior['theta'].shape,(1,10,3))
        self.assertEqual(tuple(trace.posterior['theta'].coords['variable_id'].values),b.plan.variable_ids)

    def test_sampling_graph_matches_physical_density_without_jacobian(self):
        b=build_pymc_model(example())
        values={'S':-1.,'F':3.,'G':1.5}; noise={'NO':1.1,'NB':2.1,'NR':.12}
        physical=sum(plan_logp(b.plan,values,noise).values())
        point=b.sampling_point(values,noise)
        actual=float(b.model.compile_logp(jacobian=False)(point))
        self.assertAlmostEqual(actual,physical,places=7)
        # Lower-bound and finite-interval transforms plus the three log SDs.
        jac=math.log(3.)+math.log(1.5*(5.-1.5)/5.)+sum(math.log(x) for x in noise.values())
        transformed=float(b.model.compile_logp(jacobian=True)(point))
        self.assertAlmostEqual(transformed,physical+jac,places=7)

    def test_audit_graph_cannot_be_sampled(self):
        b=build_pymc_model(example(hierarchical=False),transformed=False)
        with self.assertRaisesRegex(ValueError,'Audit graphs'): sample_model(b,SamplingConfig('s'))
