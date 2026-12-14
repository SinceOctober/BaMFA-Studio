"""Read-only exports, natural-size graph and real worker status protocol."""
import io
import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import numpy as np

from core import inference as inf
from core.complete_export import complete_download, sankey_figure
from core.demo_project import aluminium_demo
from core.display_labels import network_graph, render_network_image, network_viewport
from core.editor import set_prior, save_edited_project
from core.fingerprint import model_fingerprint
from core.project_archive import load_project_archive
from core.schema import SamplingConfig
from tests.test_inference_workspace import synthetic


class ReleasePolishTests(unittest.TestCase):
    def setUp(self):
        self.p=aluminium_demo()
        self.cfg=SamplingConfig('test-polish',chains=2,tune_per_chain=20,draws_per_chain=20,cores=1,seed=17,max_treedepth=10)

    @unittest.skipUnless(shutil.which('dot'),'Graphviz unavailable')
    def test_font_not_constrained_and_zoom(self):
        import xml.etree.ElementTree as ET
        ids=[p.id for p in self.p.processes]
        a=render_network_image(network_graph(self.p,ids,False,12)[0],'svg')
        b=render_network_image(network_graph(self.p,ids,False,28)[0],'svg')
        def width(svg): return float(ET.fromstring(svg).attrib['width'].removesuffix('pt'))
        self.assertGreater(width(b),width(a))
        self.assertIn(b'font-size="28.00"',b)
        self.assertIn('max-width:none',network_viewport(b,100))
        self.assertIn(f'width:{width(b)*96/72*1.5:.1f}px',network_viewport(b,150))

    def test_progress_reporter_counts_tune_and_draws(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'progress.json'; r=inf.ProgressReporter(path,self.cfg)
            r.write('Preparing model',0)
            for chain in (0,1):
                for i in range(40): r.callback(None,SimpleNamespace(chain=chain,draw_idx=i))
            self.assertEqual(json.loads(path.read_text())['completed'],80)
            r.write('Verifying and saving results',80)
            self.assertEqual(json.loads(path.read_text())['stage'],'Verifying and saving results')
            self.assertFalse(path.with_suffix('.tmp').exists())

    def test_progress_worker_polling_and_verified_complete(self):
        expected=inf.assemble_run(self.p,self.cfg,synthetic(self.p,self.cfg))
        proc=MagicMock(); proc.__enter__.return_value=proc; proc.returncode=0
        seen=[]
        def launch(command,**kwargs):
            # Fake worker emits genuine protocol file and verified archive, no NUTS.
            Path(command[-2]).write_bytes(save_edited_project(expected.project,expected))
            Path(command[-1]).write_text(json.dumps({'stage':'Sampling','completed':23,'total':80,'estimated_sampling_remaining':4.5}))
            proc.communicate.return_value=('','')
            return proc
        with patch('core.inference.subprocess.Popen',side_effect=launch):
            result=inf.run_isolated(self.p,self.cfg,progress=seen.append)
        self.assertEqual(seen[0]['completed'],23)
        self.assertEqual(seen[-1]['stage'],'Complete')
        self.assertEqual(seen[-1]['completed'],80)
        self.assertEqual(result.project.result_manifests,expected.project.result_manifests)

    def test_complete_zip_round_trip_and_history(self):
        first=inf.assemble_run(self.p,self.cfg,synthetic(self.p,self.cfg))
        old=first.project.result_manifests[0]; changed=set_prior(first.project,'F00',80,15)
        cfg=SamplingConfig('second',chains=2,tune_per_chain=20,draws_per_chain=20,cores=1,seed=19,max_treedepth=10)
        second=inf.assemble_run(changed,cfg,synthetic(changed,cfg),first)
        p=second.project; new=p.result_manifests[-1]
        with zipfile.ZipFile(io.BytesIO(complete_download(p,second,new.id))) as z:
            self.assertIn('README.md',z.namelist()); self.assertIn('visualisations/sankey.html',z.namelist())
            self.assertIn('visualisations/intervals.csv',z.namelist()); self.assertIn('visualisations/selected-run-draws.csv.gz',z.namelist())
            result=load_project_archive(z.read('project.bamfa'))
            self.assertEqual(model_fingerprint(result.project),model_fingerprint(p))
            self.assertEqual([x.status for x in result.project.result_manifests],['stale','current'])
            for run in (old,new):
                key=f'results/{run.id}/posterior.npz'
                self.assertEqual(z.read(key),second.result_files[key])
                self.assertEqual(result.result_files[key],second.result_files[key])

    def test_sankey_retains_links_and_uses_snapshot(self):
        archive=inf.assemble_run(self.p,self.cfg,synthetic(self.p,self.cfg))
        run=archive.project.result_manifests[0]; data,meta=inf.load_run(archive.project,archive,run.id)
        snapshot=meta['provenance']['network']; fig=sankey_figure(data,run.variable_ids,snapshot)
        from core.result_view import network_links
        _,links,_=network_links(data,run.variable_ids,snapshot)
        self.assertEqual(fig.data[0].arrangement,'fixed')
        np.testing.assert_array_equal(fig.data[0].link.value,[x[2] for x in links])
        self.assertEqual(len(fig.data[0].node.label),10)
        self.assertEqual(len(fig.data[0].link.value),20)
        snapshot['processes'][0]['name']='Edited historic name'
        self.assertEqual(sankey_figure(data,run.variable_ids,snapshot).data[0].arrangement,'snap')
