"""D09B synthetic result and execution-contract tests; no MCMC."""
from dataclasses import replace
import unittest
from unittest.mock import patch, MagicMock
import subprocess
import numpy as np
import xarray as xr
from core import editor as ed
from core import inference as inf
from core.schema import SamplingConfig
from core.results._compat import build_inference_data, group_dataset
from core.result_view import network_links, quantity_summary
from core.fingerprint import model_fingerprint
from core.project_archive import load_project_archive


def synthetic(project, cfg):
    plan=inf.check_run(project,cfg)
    rng=np.random.default_rng(15)
    values=rng.uniform(1,2,(cfg.chains,cfg.draws_per_chain,len(plan.variable_ids)))
    locations=np.stack([np.array([r.predict(v) for r in plan.enabled_rows]) for v in values.reshape(-1,len(plan.variable_ids))]).reshape(cfg.chains,cfg.draws_per_chain,-1)
    coords={'variable_id':list(plan.variable_ids),'row_id':[r.id for r in plan.enabled_rows]}
    post=xr.Dataset({'theta':(('chain','draw','variable_id'),values),'predicted_rows':(('chain','draw','row_id'),locations),'row_sd':(('chain','draw','row_id'),np.ones_like(locations))},coords=coords)
    stats=xr.Dataset({'diverging':(('chain','draw'),np.zeros(values.shape[:2],dtype=bool)),'tree_depth':(('chain','draw'),np.ones(values.shape[:2],dtype=int))})
    return build_inference_data({'posterior':post,'sample_stats':stats})


class InferenceWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.p=ed.set_balance(ed.new_project(),'P1',True,1.)
        self.cfg=SamplingConfig('test-sampling',chains=2,draws_per_chain=20,tune_per_chain=10,max_treedepth=8,cores=1)

    def test_conditional_predictive_and_balance_residual_separate(self):
        plan=inf.check_run(self.p,self.cfg); data=synthetic(self.p,self.cfg)
        one,res=inf.conditional_checks(data,plan,16); two,_=inf.conditional_checks(data,plan,16)
        rep=group_dataset(one,'posterior_predictive')['observation'].values
        self.assertTrue((rep>=0).all()); np.testing.assert_array_equal(rep,group_dataset(two,'posterior_predictive')['observation'].values)
        self.assertEqual(rep.shape,(2,20,1)); self.assertEqual(len(res),1)
        self.assertNotEqual(float(res.iloc[0].mean_residual),0.)
        self.assertFalse(np.array_equal(rep,group_dataset(data,'posterior')['predicted_rows'].values[:,:,:1]))

    def test_complete_run_and_archive_stale_history(self):
        first=inf.assemble_run(self.p,self.cfg,synthetic(self.p,self.cfg)); run=first.project.result_manifests[0]
        data,meta=inf.load_run(first.project,first,run.id)
        self.assertEqual(run.status,'current'); self.assertEqual(meta['model_fingerprint'],model_fingerprint(self.p))
        self.assertIn(f'results/{run.id}/mass-balance-residuals.csv',first.result_files)
        names,links,_=network_links(data,run.variable_ids,meta['provenance']['network']); self.assertEqual(len(links),1)
        edited=ed.set_prior(first.project,'F0',75.,10.)
        self.assertEqual(edited.result_manifests[0].status,'stale')
        cfg2=replace(self.cfg,id='test-sampling-2')
        second=inf.assemble_run(edited,cfg2,synthetic(edited,cfg2),first)
        self.assertEqual([r.status for r in second.project.result_manifests],['stale','current'])
        self.assertTrue(all(second.result_files[k]==v for k,v in first.result_files.items()))
        reopened=load_project_archive(ed.save_edited_project(second.project,second))
        result,_=inf.load_run(reopened.project,reopened,run.id)
        np.testing.assert_array_equal(inf.theta_array(result,run.variable_ids),inf.theta_array(data,run.variable_ids))
        summary,diag,metrics=quantity_summary(data,run.variable_ids,8)
        self.assertEqual(len(summary),1); self.assertEqual(metrics['divergence_count'],0)

    def test_wrong_coordinates_and_incomplete_run_rejected(self):
        data=synthetic(self.p,self.cfg)
        post=group_dataset(data,'posterior').assign_coords(variable_id=['wrong'])
        with self.assertRaisesRegex(ValueError,'coordinates'):
            inf.assemble_run(self.p,self.cfg,build_inference_data({'posterior':post}))
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            inf.assemble_run(self.p,replace(self.cfg,draws_per_chain=21),data)

    def test_limits_precede_worker_start(self):
        with patch('core.inference.subprocess.Popen') as popen:
            with self.assertRaises(ValueError): inf.run_isolated(self.p,replace(self.cfg,cores=2))
            with self.assertRaises(ValueError): inf.run_isolated(self.p,replace(self.cfg,draws_per_chain=1001))
            with patch('core.inference.MAX_LATENT',0):
                with self.assertRaises(ValueError): inf.run_isolated(self.p,self.cfg)
            popen.assert_not_called()

    def test_worker_timeout_preserves_original(self):
        worker=MagicMock(); worker.__enter__.return_value=worker
        worker.communicate.side_effect=[subprocess.TimeoutExpired('worker',1),('','')]
        original=model_fingerprint(self.p)
        with patch('core.inference.subprocess.Popen',return_value=worker),patch('core.inference.os.killpg',create=True),patch('core.inference.os.name','posix'):
            with self.assertRaisesRegex(RuntimeError,'five-minute'): inf.run_isolated(self.p,self.cfg)
        self.assertEqual(model_fingerprint(self.p),original); self.assertFalse(self.p.result_manifests)

    def test_worker_entrypoint_with_injected_sampler(self):
        import json
        import tempfile
        from pathlib import Path
        from core.schema import to_primitive
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); inp=root/'input.bamfa'; settings=root/'settings.json'; out=root/'output.bamfa'
            inp.write_bytes(ed.save_edited_project(self.p))
            settings.write_text(json.dumps(to_primitive(self.cfg)))
            with patch('core.pymc_backend.build_pymc_model',return_value=object()) as builder, patch('core.pymc_backend.sample_model',return_value=synthetic(self.p,self.cfg)) as sampler, patch('sys.argv',['core.inference',str(inp),str(settings),str(out)]):
                inf.main()
                builder.assert_called_once(); sampler.assert_called_once()
            result=load_project_archive(out.read_bytes())
            self.assertEqual(len(result.project.result_manifests),1)
            self.assertEqual(result.project.result_manifests[0].status,'current')

    def test_singleton_coordinate_backward_compatibility(self):
        import json
        import tempfile
        from pathlib import Path
        from core.results import save_result_bundle,load_result_bundle
        data=synthetic(self.p,self.cfg)
        with tempfile.TemporaryDirectory() as tmp:
            save_result_bundle(data,tmp,model_fingerprint=model_fingerprint(self.p))
            path=Path(tmp)/'metadata.json'; meta=json.loads(path.read_text())
            c=next(g for g in meta['groups'] if g['name']=='posterior')['coords']['variable_id']
            self.assertEqual(c['values'],['F0'])
            c['values']='F0' # legacy singleton flattening bug
            path.write_text(json.dumps(meta))
            loaded,_=load_result_bundle(tmp)
            self.assertEqual(list(inf.theta_array(loaded,('F0',)).coords['variable_id'].values),['F0'])

    def test_native_release_example(self):
        from pathlib import Path
        from core.version import VERSION
        loaded=load_project_archive((Path(__file__).parents[1]/'examples'/'Starter-v0.4.bamfa').read_bytes())
        self.assertEqual(loaded.manifest['app_version'], VERSION)
        self.assertFalse(loaded.project.result_manifests)
        self.assertTrue(VERSION.startswith('0.4.0'))
        self.assertEqual(len(inf.compile_model(loaded.project).variable_ids),1)
