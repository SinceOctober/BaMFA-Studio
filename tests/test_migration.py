"""Deterministic legacy project migration; no MCMC."""
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from dataclasses import replace

import numpy as np
import model as legacy
import project_io as legacy_io
from core.compiler import compile_model
from core.migration import migrate_legacy_model, open_project_file
from core.project_archive import build_project_archive, extract_result_bundles
from core.results import load_result_bundle
from core.results._compat import group_dataset, group_names
from core.fingerprint import refresh_result_status


def old_archive_with_results():
    model=legacy.tutorial(); m=legacy.design(model); rng=np.random.default_rng(40)
    chains=rng.uniform(1,20,(2,10,len(m['keys'])))
    chains[:,:,0]-=10
    rep=rng.uniform(1,20,(20,len(m['Y'])))
    diag=np.ones((len(m['keys']),3)); diag[0,0]=np.nan
    res=dict(samples=chains.reshape(20,-1),chain_samples=chains,rep=rep,
             diagnostics=diag,divergences=np.array(2))
    return model,res,legacy_io.build_project_archive(model,'Historical model',dict(fingerprint=legacy.fingerprint(model),settings=(2,10,10),res=res))


class MigrationTests(unittest.TestCase):
    def test_existing_example(self):
        path=Path(__file__).resolve().parents[1]/'examples'/'First-BaMFA-model.bamfa'
        raw=path.read_bytes(); opened=open_project_file(raw,path.name)
        self.assertTrue(opened.migrated); self.assertEqual(opened.source_schema_version,1)
        self.assertEqual(len(opened.archive.project.variables),4)
        self.assertEqual(path.read_bytes(),raw)
        self.assertFalse(open_project_file(opened.payload,'converted.bamfa').migrated)

    def test_matrix_order_parameters_and_zero_observation(self):
        model=legacy.tutorial(); model['flows'].reverse(); model['flows'][0].update(observed=0.,tau=.8)
        project=migrate_legacy_model(model,name='Reordered')
        compiled=compile_model(project); old=legacy.design(model)
        np.testing.assert_array_equal([r.numerator.coefficients for r in compiled.enabled_rows],old['X'])
        np.testing.assert_array_equal([r.observed for r in compiled.enabled_rows],old['Y'])
        self.assertEqual([p.scale for p in compiled.priors],list(old['sigma']))
        self.assertEqual(compiled.variable_ids,('S_1','U_1_3','U_1_2','U_0_1'))
        self.assertTrue(any(o.value==0 for o in project.observations))
        self.assertEqual(len(project.constraints),1)

    def test_v02_json_and_unobserved_draft(self):
        model=legacy.starter(); model['flows'][0].update(observed=None,tau=None)
        opened=open_project_file(json.dumps(model).encode(),'draft.json')
        self.assertEqual(opened.source_schema_version,0); self.assertFalse(opened.archive.project.observations)
        self.assertEqual(len(opened.archive.project.variables),1)

    def test_results_arrays_migrate_without_inventing_stats(self):
        model,original,raw=old_archive_with_results()
        opened=open_project_file(raw,'historical.bamfa'); project=opened.archive.project
        self.assertEqual(len(project.result_manifests),1)
        run=project.result_manifests[0]; self.assertEqual(run.status,'current')
        with tempfile.TemporaryDirectory() as tmp:
            extract_result_bundles(opened.archive,tmp)
            idata,metadata=load_result_bundle(Path(tmp)/'results'/run.id)
            np.testing.assert_array_equal(group_dataset(idata,'posterior')['theta'].values,original['chain_samples'])
            np.testing.assert_array_equal(group_dataset(idata,'posterior_predictive')['legacy_rows'].values.reshape(original['rep'].shape),original['rep'])
            np.testing.assert_array_equal(group_dataset(idata,'legacy_diagnostics')['reported_diagnostics'].values,original['diagnostics'])
            self.assertEqual(int(group_dataset(idata,'legacy_diagnostics')['reported_divergences'].values),2)
            self.assertNotIn('sample_stats',group_names(idata))
            self.assertIsNone(metadata['divergence_count']); self.assertEqual(metadata['provenance']['reported_divergences'],2)
            self.assertEqual(metadata['provenance']['origin'],'legacy-studio-v0.3')
            self.assertEqual(metadata['sampling_settings'],{'chains':2,'draws_per_chain':10,'tune_per_chain':10})
            prior=replace(project.resolved_parameters.priors[0],location=20.)
            edited=replace(project,resolved_parameters=replace(project.resolved_parameters,priors=(prior,*project.resolved_parameters.priors[1:])))
            self.assertEqual(refresh_result_status(edited).result_manifests[0].status,'stale')
            saved=build_project_archive(edited,result_directories={run.id:Path(tmp)/'results'/run.id})
            self.assertEqual(open_project_file(saved,'edited.bamfa').archive.project.result_manifests[0].status,'stale')

    def test_reject_misaligned_legacy_metadata(self):
        _,_,raw=old_archive_with_results()
        with zipfile.ZipFile(io.BytesIO(raw)) as z: files={n:z.read(n) for n in z.namelist()}
        meta=json.loads(files['results/metadata.json']); meta['variable_names'].reverse()
        files['results/metadata.json']=json.dumps(meta).encode()
        manifest=json.loads(files['manifest.json']); manifest['files_sha256']['results/metadata.json']=legacy_io.sha256(files['results/metadata.json']); files['manifest.json']=json.dumps(manifest).encode()
        out=io.BytesIO()
        with zipfile.ZipFile(out,'w') as z:
            for name,data in files.items(): z.writestr(name,data)
        with self.assertRaisesRegex(ValueError,'labels'): open_project_file(out.getvalue(),'bad.bamfa')

    def test_nested_duplicate_arrays_rejected(self):
        _,_,raw=old_archive_with_results()
        with zipfile.ZipFile(io.BytesIO(raw)) as z: files={n:z.read(n) for n in z.namelist()}
        inner=io.BytesIO(files['results/posterior.npz'])
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            with zipfile.ZipFile(inner,'a') as z: z.writestr('samples.npy',b'bad')
        files['results/posterior.npz']=inner.getvalue()
        out=io.BytesIO()
        with zipfile.ZipFile(out,'w') as z:
            for name,data in files.items(): z.writestr(name,data)
        with self.assertRaisesRegex(ValueError,'duplicate'): open_project_file(out.getvalue(),'bad.bamfa')

    def test_invalid_version_and_path(self):
        for name,data in [('manifest.json',b'{"format":"bamfa-studio-project","schema_version":9}'),('../escape',b'x')]:
            out=io.BytesIO()
            with zipfile.ZipFile(out,'w') as z: z.writestr(name,data)
            with self.assertRaises(ValueError): open_project_file(out.getvalue(),'bad.bamfa')

if __name__=='__main__': unittest.main()
