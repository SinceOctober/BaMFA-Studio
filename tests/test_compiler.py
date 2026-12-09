"""Compiler tests use synthetic models, not private reference data."""
import unittest
from dataclasses import replace
from core.schema import *
from core.compiler import compile_model


class CompilerTests(unittest.TestCase):
    def project(self):
        p=(Process('P0','Source'),Process('P1','Target'))
        a=Variable.mass_flow(id='F0',source_process_id='P0',target_process_id='P1',unit='t')
        b=Variable.mass_flow(id='F1',source_process_id='P0',target_process_id='P1',unit='t',status=VariableStatus.FIXED,fixed_value=2.)
        z=Variable.stock_change(id='S1',process_id='P1',unit='t',status=VariableStatus.STRUCTURAL_ZERO,fixed_value=0.)
        e=LinearExpression('E',(LinearTerm('F0'),LinearTerm('F0',2.),LinearTerm('F1',2.),LinearTerm('S1')), 't', constant=1.)
        den=LinearExpression('D',(LinearTerm('F0'),),'t')
        r=RatioExpression('R','E','D')
        obs=(Observation('O','E',5.,'t',noise_specification_id='N'),Observation('OR','R',1.,'1',status=ObservationStatus.DISABLED))
        prior=PriorSpecification('PR','F0','truncated_normal',2.,1.,lower_bound=0.)
        noise=NoiseSpecification('N',('O',),'observation',NoiseDistribution.FIXED,fixed_sd=1.)
        resolved=ResolvedModelParameters('native-bamfa','1.0.0',(prior,),(noise,))
        return Project('test','Test',ModelKind.BAMFA,'t','2026',p,(a,b,z),linear_expressions=(e,den),ratio_expressions=(r,),observations=obs,resolved_parameters=resolved)

    def test_fixed_offset_and_duplicate_coefficients(self):
        c=compile_model(self.project())
        self.assertEqual(c.variable_ids,('F0',))
        self.assertEqual(c.linear_rows[0].numerator.coefficients,(3.,))
        self.assertEqual(c.linear_rows[0].numerator.constant,5.)
        self.assertEqual(c.linear_rows[0].predict([2.]),11.)

    def test_disabled_ratio_does_not_enter_likelihood(self):
        p=self.project()
        self.assertEqual(compile_model(p).ratio_rows,())
        c=compile_model(p,include_disabled_ratios=True)
        self.assertFalse(c.ratio_rows[0].enabled)
        self.assertEqual(len(c.enabled_rows),1)
        self.assertEqual(c.ratio_rows[0].predict([2.]),5.5)
        with self.assertRaises(ZeroDivisionError): c.ratio_rows[0].predict([0.])

    def test_missing_resolved_parameters_blocks_compilation(self):
        with self.assertRaises(ValueError): compile_model(replace(self.project(),resolved_parameters=None))

    def test_bamefa_not_silently_compiled(self):
        with self.assertRaises(NotImplementedError): compile_model(replace(self.project(),model_kind=ModelKind.BAMEFA))

    def test_empty_fixed_ratio_denominator_is_rejected(self):
        p=self.project()
        # Fixed value zero, which is not a structural_zero status.
        v=replace(p.variables[1],fixed_value=0.)
        d=LinearExpression('D',(LinearTerm('F1'),),'t')
        p=replace(p,variables=(p.variables[0],v,p.variables[2]),linear_expressions=(p.linear_expressions[0],d))
        with self.assertRaisesRegex(ValueError,'zero denominator'): compile_model(p,include_disabled_ratios=True)
