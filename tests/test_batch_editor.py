import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import xarray as xr

from core import batch_editor as b, editor as ed, schema as s
from core.compiler import compile_model
from core.demo_project import aluminium_demo
from core.fingerprint import model_fingerprint
from core.project_archive import build_project_archive, load_project_archive
from core.results._compat import build_inference_data
from core.results.store import save_result_bundle
from core.results.integration import attach_result_bundle
from core.construction_import import import_construction


class BatchEditorTests(unittest.TestCase):
    def apply(self,p,t,rows):
        return b.apply_table(p,t,rows,expected_fingerprint=model_fingerprint(p))

    def test_csv_roundtrip_noop(self):
        p=aluminium_demo()
        for table in b.COLUMNS:
            self.assertIs(self.apply(p,table,b.read_csv(p,table,b.export_csv(p,table))),p)

    def test_prior_updates_match_single_editor_and_preserve_structure(self):
        p=aluminium_demo(); rows=b.table_rows(p,'priors')
        rows[0]['sd']=12.5; rows[-1]['location']=-3
        q=self.apply(p,'priors',list(reversed(rows)))
        expected=ed.set_prior(ed.set_prior(p,rows[0]['id'],rows[0]['location'],12.5),rows[-1]['id'],-3,rows[-1]['sd'])
        self.assertEqual(q,expected)
        self.assertEqual(compile_model(p).enabled_rows,compile_model(q).enabled_rows)
        self.assertEqual(q.variables,p.variables)

    def test_invalid_transaction_no_partial_changes(self):
        p=aluminium_demo(); fp=model_fingerprint(p); rows=b.table_rows(p,'priors')
        rows[0]['location']=42
        for bad in (0,-1,float('nan'),float('inf'),'bad',None):
            rows[-1]['sd']=bad
            with self.assertRaises(ValueError): self.apply(p,'priors',rows)
            self.assertEqual(model_fingerprint(p),fp)

    def test_ids_columns_stale_and_csv_structure(self):
        p=aluminium_demo(); rows=b.table_rows(p,'priors')
        for bad in (rows[:-1],rows+[rows[0]], [{**rows[0],'id':'Other'},*rows[1:]], [{**rows[0],'distribution':'normal'},*rows[1:]]):
            with self.assertRaises(ValueError): self.apply(p,'priors',bad)
        q=ed.set_prior(p,'F00',10,10)
        with self.assertRaises(ValueError): b.read_csv(q,'priors',b.export_csv(p,'priors'))
        with self.assertRaises(ValueError): b.read_csv(p,'priors',b'bad,columns\n1,2\n')
        with self.assertRaises(ValueError): b.read_csv(p,'priors',b'x'*(b.MAX_CSV_BYTES+1))
        with self.assertRaises(ValueError): b.apply_table(q,'priors',rows,expected_fingerprint=model_fingerprint(p))

    def test_observed_zero_missing_and_disabled(self):
        p=aluminium_demo(); rows=b.table_rows(p,'observations')
        rows[0]['value']=0; rows[1].update(status='missing',value=None); rows[2].update(status='disabled',value=None)
        q=self.apply(p,'observations',rows)
        self.assertEqual(q.observations[0].value,0)
        self.assertIsNone(q.observations[1].value)
        self.assertEqual(len(compile_model(q).enabled_rows),10)
        self.assertIs(self.apply(q,'observations',b.read_csv(q,'observations',b.export_csv(q,'observations'))),q)
        rows[1]['value']=0
        with self.assertRaises(ValueError): self.apply(p,'observations',rows)
        rows=b.table_rows(p,'observations'); rows[0]['value']=-1
        with self.assertRaises(ValueError): self.apply(p,'observations',rows)

    def test_fixed_noise_shared_and_hierarchical_excluded(self):
        p=aluminium_demo(); r=p.resolved_parameters; n0,n1,*remaining=r.noise_specifications
        shared=replace(n0,target_ids=(*n0.target_ids,*n1.target_ids),scope='shared')
        obs=tuple(replace(o,noise_specification_id=n0.id) if o.noise_specification_id==n1.id else o for o in p.observations)
        hierarchical=replace(remaining[0],distribution=s.NoiseDistribution.INVERSE_GAMMA,scope='per_observation',fixed_sd=None,alpha=4.,beta=3.)
        p=replace(p,observations=obs,resolved_parameters=replace(r,noise_specifications=(shared,hierarchical,*remaining[1:])))
        rows=b.table_rows(p,'noise'); self.assertEqual(len(rows),4); rows[0]['sd']=3.
        q=self.apply(p,'noise',rows); self.assertEqual(q.resolved_parameters.noise_specifications[0].fixed_sd,3.)
        self.assertEqual(q.resolved_parameters.noise_specifications[1:],p.resolved_parameters.noise_specifications[1:])
        self.assertEqual(q.observations,p.observations)
        self.assertEqual(compile_model(q).linear_rows,compile_model(p).linear_rows)

    def test_imported_provenance_and_profile_preserved(self):
        p=import_construction(Path(__file__).parent/'fixtures/construction_aggregates_2019',model_unit='kt')
        rows=b.table_rows(p,'priors'); rows[0]['sd']*=2
        q=self.apply(p,'priors',rows)
        self.assertEqual(p.source_records,q.source_records); self.assertEqual(p.prior_evidence,q.prior_evidence)
        self.assertEqual(p.profile_id,q.profile_id)
        self.assertEqual(compile_model(p).enabled_rows,compile_model(q).enabled_rows)

    def test_history_archive_and_status_guard(self):
        p=ed.new_project(); cfg=s.SamplingConfig('config-test',chains=2,draws_per_chain=10,tune_per_chain=10)
        data=build_inference_data({'posterior':xr.Dataset({'theta':(('chain','draw','variable_id'),np.ones((2,10,1)))},coords={'variable_id':['F0']})})
        with TemporaryDirectory() as tmp:
            run=Path(tmp)/'run'; save_result_bundle(data,run,model_fingerprint=model_fingerprint(p),run_id='run-test')
            p=attach_result_bundle(p,run,cfg)
            archive=load_project_archive(build_project_archive(p,result_directories={'run-test':run}))
            rows=b.table_rows(p,'observations'); rows[0].update(status='missing',value=None)
            with self.assertRaises(ValueError): self.apply(p,'observations',rows)
            rows=b.table_rows(p,'priors'); rows[0]['sd']=25
            q=self.apply(p,'priors',rows)
            restored=load_project_archive(ed.save_edited_project(q,archive))
            self.assertEqual(restored.project.result_manifests[0].status,'stale')
            self.assertEqual(restored.result_files,archive.result_files)
