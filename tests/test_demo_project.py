import unittest
from unittest.mock import patch
from pathlib import Path
from core.demo_project import aluminium_demo, reference_point, MEASUREMENTS
from core.compiler import compile_model
from core.fingerprint import model_fingerprint
from core.inference import check_run
from core.schema import SamplingConfig, VariableRole
from core.project_archive import load_project_archive
from core.editor import save_edited_project, set_prior


class DemoTests(unittest.TestCase):
    def test_counts_and_balanced_reference(self):
        p=aluminium_demo(); plan=compile_model(p)
        self.assertEqual(len(p.processes),10)
        self.assertEqual(sum(v.role==VariableRole.FLOW for v in p.variables),20)
        self.assertEqual(len(plan.variable_ids),21)
        self.assertEqual(len(p.observations),6)
        self.assertEqual({c.process_id for c in p.constraints},{f'P{i}' for i in range(2,8)})
        x=[reference_point()[i] for i in plan.variable_ids]
        self.assertEqual([r.predict(x) for r in plan.enabled_rows if r.id in {c.id for c in p.constraints}],[0.]*6)
        self.assertTrue(all(reference_point()[f'F{i:02d}']!=value for i,value,_ in MEASUREMENTS))

    def test_browser_limits_and_no_automatic_sampling(self):
        with patch('core.inference.subprocess.Popen') as worker:
            p=aluminium_demo()
            cfg=SamplingConfig('demo',chains=2,tune_per_chain=250,draws_per_chain=250,max_treedepth=10,cores=1)
            self.assertEqual(len(check_run(p,cfg).enabled_rows),12)
            worker.assert_not_called()
        self.assertFalse(p.result_manifests)

    def test_independent_instances_and_archive(self):
        a,b=aluminium_demo(),aluminium_demo()
        self.assertNotEqual(a.project_id,b.project_id)
        self.assertEqual(model_fingerprint(a),model_fingerprint(b))
        edited=set_prior(a,'F00',80,15)
        self.assertNotEqual(model_fingerprint(edited),model_fingerprint(b))
        self.assertEqual(load_project_archive(save_edited_project(a)).project,a)
        from core.version import VERSION
        archive=load_project_archive((Path(__file__).parents[1]/'examples/Aluminium-cycle-demo.bamfa').read_bytes())
        self.assertEqual(archive.manifest['app_version'],VERSION)
        packaged=archive.project
        self.assertEqual(model_fingerprint(packaged),model_fingerprint(b))
        self.assertFalse(packaged.result_manifests)
