"""Prior scenarios use verified independent snapshots; no MCMC."""
import io
import json
import unittest
import zipfile
from dataclasses import replace
from core import inference as inf, editor as ed
from core.demo_project import aluminium_demo
from core.fingerprint import model_fingerprint
from core.batch_editor import table_rows
from core.schema import SamplingConfig
from core.prior_comparison import scenario_models, verified_record, comparison_tables, comparison_zip
from core.project_archive import load_project_archive
from tests.test_inference_workspace import synthetic


class PriorComparisonTests(unittest.TestCase):
    def setUp(self):
        self.p=ed.set_balance(ed.new_project(),'P1',True,1.)
        self.cfg=SamplingConfig('comparison-test',chains=2,draws_per_chain=20,tune_per_chain=20,cores=1,max_treedepth=8)

    def test_factors_only_change_prior_scales(self):
        base=aluminium_demo(); before=model_fingerprint(base)
        models=scenario_models(base,[1.,.5,.75,1.5,2.])
        self.assertEqual(model_fingerprint(models['P1']),before)
        for label,factor in zip(models,[1.,.5,.75,1.5,2.]):
            p=models[label]
            self.assertEqual(p.variables,base.variables); self.assertEqual(p.observations,base.observations)
            self.assertEqual(p.constraints,base.constraints)
            self.assertEqual(p.resolved_parameters.noise_specifications,base.resolved_parameters.noise_specifications)
            for a,b in zip(table_rows(base,'priors'),table_rows(p,'priors')):
                self.assertEqual(a['location'],b['location']); self.assertAlmostEqual(a['sd']*factor,b['sd'])
        self.assertEqual(model_fingerprint(base),before)

    def test_invalid_scenarios(self):
        for factors in ([],[.5],[1,1],[1,0],[1,float('nan')],[1,2,3,4,5,6]):
            with self.subTest(factors=factors),self.assertRaises(ValueError): scenario_models(self.p,factors)

    def payload(self,p,cfg):
        run=inf.assemble_run(p,cfg,synthetic(p,cfg)); return ed.save_edited_project(run.project,run)

    def test_verified_records_reject_wrong_snapshot_and_settings(self):
        models=scenario_models(self.p,[1.,.5]); payload=self.payload(models['P1'],self.cfg)
        record=verified_record(models['P1'],self.cfg,payload)
        self.assertEqual(len(record['intervals']),1)
        with self.assertRaisesRegex(ValueError,'expected model'): verified_record(models['P2'],self.cfg,payload)
        with self.assertRaisesRegex(ValueError,'sampling settings'): verified_record(models['P1'],replace(self.cfg,seed=99),payload)

    def test_comparison_zip_round_trip(self):
        factors=[1.,.5,2.]; models=scenario_models(self.p,factors)
        records={k:verified_record(models[k],self.cfg,self.payload(models[k],replace(self.cfg,id='sampling-'+k))) for k in ('P1','P2')}
        intervals,metrics,balance=comparison_tables(records)
        self.assertEqual(set(intervals.scenario),{'P1','P2'}); self.assertEqual(len(metrics),2); self.assertEqual(len(balance),2)
        with zipfile.ZipFile(io.BytesIO(comparison_zip(self.p,factors,self.cfg,records))) as z:
            self.assertIsNone(z.testzip()); self.assertEqual(z.read('scenarios/P1.bamfa'),records['P1']['payload'])
            self.assertEqual(z.read('scenarios/P2.bamfa'),records['P2']['payload'])
            self.assertFalse(load_project_archive(z.read('scenarios/P3.bamfa')).project.result_manifests)
            self.assertEqual(json.loads(z.read('comparison.json'))['factors']['P2'],.5)
        self.assertFalse(self.p.result_manifests)
