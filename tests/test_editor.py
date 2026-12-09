import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from core import editor as ed
from core import schema as s
from core.compiler import compile_model
from core.construction_import import import_construction
from core.project_archive import load_project_archive
from core.fingerprint import model_fingerprint
from core.results.integration import attach_result_bundle
from core.results.store import save_result_bundle
from core.results._compat import build_inference_data
from core.migration import open_project_file


class EditorTests(unittest.TestCase):
    def test_starter_is_compilable_and_round_trips(self):
        p=ed.new_project(); self.assertEqual(len(p.processes),2)
        report,plan=ed.validate_model(p)
        self.assertTrue(report.is_valid,report.format()); self.assertEqual(plan.variable_ids,('F0',))
        q=load_project_archive(ed.save_edited_project(p)).project
        self.assertEqual(model_fingerprint(p),model_fingerprint(q))

    def test_add_process_flow_and_stock_rebuilds_balance(self):
        p=ed.new_project(); p=ed.set_balance(p,'P1',True,2)
        p=ed.add_process(p,'Product'); target=p.processes[-1].id
        p=ed.add_variable(p,source='P1',target=target,id='F1'); p=ed.set_prior(p,'F1',80,5)
        p=ed.add_variable(p,process='P1',id='S1'); p=ed.set_prior(p,'S1',0,2)
        plan=compile_model(p); balance=next(r for r in plan.linear_rows if r.kind=='mass_balance')
        self.assertEqual(balance.numerator.coefficients,(-1.,1.,1.))
        p=ed.rename_process(p,target,'Output'); self.assertEqual(p.processes[-1].id,target)

    def test_missing_prior_blocks_inference_not_save(self):
        p=ed.add_variable(ed.new_project(),source='P1',target='P0',id='F1')
        report,plan=ed.validate_model(p); self.assertFalse(report.is_valid); self.assertIsNone(plan)
        self.assertTrue(ed.save_edited_project(p))

    def test_zero_observation_distinct_from_structural_zero(self):
        p=ed.new_project(); o=p.observations[0]
        p=ed.set_observation(p,o.id,0.,'observed')
        self.assertEqual(compile_model(p).linear_rows[0].observed,0.)
        p=ed.add_variable(p,source='P1',target='P0',status='structural_zero',id='F1')
        self.assertEqual(p.variables[-1].fixed_value,0.); self.assertEqual(compile_model(p).variable_ids,('F0',))
        p=ed.set_observation(p,o.id,0.,'missing'); self.assertIsNone(p.observations[0].value)

    def test_ratio_and_aggregate_use_real_expressions(self):
        p=ed.add_variable(ed.new_project(),source='P1',target='P0',id='F1'); p=ed.set_prior(p,'F1',10,2)
        p=ed.add_observation(p,('F0','F1'),value=110,sd=5,label='Total')
        p=ed.add_observation(p,('F0',),denominator=('F1',),value=10,sd=.2,label='Ratio')
        plan=compile_model(p); self.assertEqual(plan.linear_rows[-1].predict((100,10)),110)
        self.assertEqual(plan.ratio_rows[0].predict((100,10)),10)
        p=ed.set_observation(p,p.observations[-1].id,10,'disabled')
        self.assertEqual(len(compile_model(p).ratio_rows),0)

    def test_delete_guard_and_remove_dependencies(self):
        p=ed.new_project()
        with self.assertRaises(ValueError): ed.remove_variable(p,'F0')
        p=ed.remove_observation(p,p.observations[0].id); p=ed.remove_variable(p,'F0')
        p=ed.remove_process(p,'P0'); self.assertEqual(len(p.variables),0)

    def test_imported_topology_protected_and_prior_override(self):
        p=import_construction(Path(__file__).parent/'fixtures/construction_aggregates_2019',model_unit='kt')
        with self.assertRaises(ValueError): ed.add_process(p,'Not permitted')
        old=p.resolved_parameters.priors[0]; q=ed.set_prior(p,old.variable_id,old.location,old.scale*2)
        new=next(x for x in q.resolved_parameters.priors if x.variable_id==old.variable_id)
        self.assertEqual(new.scale,old.scale*2); self.assertIsNone(new.source_variance)
        self.assertTrue(new.metadata['manual_override']); self.assertEqual(p.source_records,q.source_records)
        self.assertTrue(ed.validate_model(q)[0].is_valid)

    def test_saved_run_survives_edit_and_archive(self):
        import xarray as xr
        p=ed.new_project(); config=s.SamplingConfig('test-config',chains=2,draws_per_chain=10,tune_per_chain=10)
        idata=build_inference_data({'posterior':xr.Dataset({'theta':(('chain','draw','variable_id'),np.full((2,10,1),100.))},coords={'variable_id':['F0']})})
        with TemporaryDirectory() as tmp:
            run=Path(tmp)/'run'; save_result_bundle(idata,run,model_fingerprint=model_fingerprint(p),run_id='run-test')
            p=attach_result_bundle(p,run,config)
            from core.project_archive import build_project_archive
            original=load_project_archive(build_project_archive(p,result_directories={'run-test':run}))
            edited=ed.set_prior(original.project,'F0',99,30)
            self.assertEqual(edited.result_manifests[0].status,'stale')
            saved=load_project_archive(ed.save_edited_project(edited,original))
            self.assertEqual(saved.project.result_manifests[0].status,'stale')
            self.assertEqual(saved.result_files,original.result_files)

    def test_upload_adapter_and_filename_guards(self):
        root=Path(__file__).parent/'fixtures/construction_aggregates_2019'
        files={name:(root/name).read_bytes() for name in ed.CONSTRUCTION_FILES}
        p=ed.import_case_files('Construction',files,unit='kt')
        self.assertEqual(len(compile_model(p).ratio_rows),81)
        with self.assertRaises(ValueError): ed.import_case_files('Construction',{**files,'../bad.txt':b''},unit='kt')
        with self.assertRaises(ValueError): ed.import_case_files('Wood',{'../bad.xlsx':b''},unit='t')
        with self.assertRaises(ValueError): ed.import_case_files('Construction',files,unit='')

    def test_legacy_open_and_resave(self):
        path=Path(__file__).parents[1]/'examples/First-BaMFA-model.bamfa'
        opened=open_project_file(path.read_bytes(),path.name)
        self.assertTrue(opened.migrated)
        p=opened.archive.project
        self.assertEqual(load_project_archive(ed.save_edited_project(p,opened.archive)).project.project_id,p.project_id)

if __name__=='__main__': unittest.main()
