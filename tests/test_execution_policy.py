"""Execution policy tests without a sampler."""
import os
import unittest
from dataclasses import replace
from unittest.mock import patch, MagicMock
from core import inference as inf, editor as ed
from core.schema import SamplingConfig
from core.execution_policy import execution_limits, estimated_array_bytes


class ExecutionPolicyTests(unittest.TestCase):
    def setUp(self):
        self.p = ed.set_balance(ed.new_project(), 'P1', True, 1.)
        self.cfg = SamplingConfig('local-test', chains=2, draws_per_chain=20, tune_per_chain=20, max_treedepth=8, cores=1)

    def test_default_online_ignores_project_metadata(self):
        with patch.dict(os.environ, {'BAMFA_EXECUTION_MODE':'online'}):
            self.assertFalse(execution_limits().research)
            with self.assertRaises(ValueError):
                inf.check_run(self.p, replace(self.cfg, cores=2, metadata={'execution_mode':'local-research'}))
            with self.assertRaises(ValueError):
                inf.check_run(self.p, replace(self.cfg, draws_per_chain=1001))
            self.assertEqual(inf.worker_timeout(replace(self.cfg, metadata={'worker_timeout_seconds':7200}), execution_limits()), 300)

    def test_local_settings_and_cpu_limit(self):
        with patch.dict(os.environ, {'BAMFA_EXECUTION_MODE':'local-research'}), patch('core.execution_policy.os.cpu_count',return_value=2):
            cfg=replace(self.cfg,cores=2,draws_per_chain=1200,metadata={'worker_timeout_seconds':3600})
            self.assertTrue(execution_limits().research)
            inf.check_run(self.p,cfg)
            self.assertEqual(inf.worker_timeout(cfg,execution_limits()),3600)
            with self.assertRaises(ValueError): inf.check_run(self.p,replace(cfg,chains=4,cores=3))
            with self.assertRaises(ValueError): inf.check_run(self.p,replace(cfg,metadata={'worker_timeout_seconds':7201}))
            with self.assertRaises(ValueError): inf.check_run(self.p,replace(cfg,cores=True))

    def test_local_array_budget(self):
        with patch.dict(os.environ, {'BAMFA_EXECUTION_MODE':'local-research'}):
            plan=inf.check_run(self.p,self.cfg)
            self.assertGreater(estimated_array_bytes(plan,self.cfg),0)
            with patch('core.inference.LOCAL_ARRAY_BUDGET',1):
                with self.assertRaisesRegex(ValueError,'planning budget'): inf.check_run(self.p,self.cfg)

    def test_local_timeout_terminates_worker(self):
        import subprocess
        worker=MagicMock(); worker.__enter__.return_value=worker
        worker.communicate.side_effect=[subprocess.TimeoutExpired('worker',600),('','')]
        cfg=replace(self.cfg,metadata={'worker_timeout_seconds':600})
        with patch.dict(os.environ, {'BAMFA_EXECUTION_MODE':'local-research'}),patch('core.inference.subprocess.Popen',return_value=worker),patch('core.inference.os.killpg') as kill:
            with self.assertRaisesRegex(RuntimeError,'600-second local limit'): inf.run_isolated(self.p,cfg)
        self.assertEqual(worker.communicate.call_args_list[0].kwargs['timeout'],600)
        kill.assert_called_once()

    def test_parallel_progress_counts_each_chain_once(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            r=inf.ProgressReporter(Path(tmp)/'progress.json',self.cfg)
            for chain,idx in [(0,0),(1,0),(0,5),(1,4),(0,3),(1,4)]:
                r.callback(None,SimpleNamespace(chain=chain,draw_idx=idx))
            self.assertEqual(sum(r.counts.values()),11)
            self.assertEqual(r.total,80)

    def test_process_lock_prevents_parallel_jobs_and_releases_on_failure(self):
        self.assertTrue(inf._JOB_LOCK.acquire(blocking=False))
        try:
            with patch('core.inference.subprocess.Popen') as worker:
                with self.assertRaisesRegex(RuntimeError,'Another inference job'): inf.run_isolated(self.p,self.cfg)
                worker.assert_not_called()
        finally: inf._JOB_LOCK.release()
        with patch('core.inference._run_isolated',side_effect=ValueError('failed')):
            with self.assertRaises(ValueError): inf.run_isolated(self.p,self.cfg)
        self.assertTrue(inf._JOB_LOCK.acquire(blocking=False)); inf._JOB_LOCK.release()

    def test_construction_plan_admitted_locally_not_online(self):
        from pathlib import Path
        from core.construction_import import import_construction
        p=import_construction(Path(__file__).parent/'fixtures'/'construction_aggregates_2019',model_unit='kt')
        with patch.dict(os.environ,{'BAMFA_EXECUTION_MODE':'online'}):
            with self.assertRaises(ValueError): inf.check_run(p,self.cfg)
        with patch.dict(os.environ,{'BAMFA_EXECUTION_MODE':'local-research'}):
            plan=inf.check_run(p,replace(self.cfg,draws_per_chain=1000,tune_per_chain=1000))
            self.assertEqual(len(plan.variable_ids),165)
            self.assertEqual(len(plan.enabled_rows),140)
