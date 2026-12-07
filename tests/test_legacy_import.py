"""Small, synthetic legacy inputs exercise the raw importer independently."""
import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path
from core.compiler import compile_model
from core.legacy_import import import_aluminium,import_wood,AL_FILES,WOOD_SHEETS
from core.profiles import ALUMINIUM_WANG_ARCHIVE,WOOD_ELEMENTTRACKER_ARCHIVE
from core.schema import NoiseDistribution,ObservationStatus,VariableStatus,project_to_dict,project_from_dict

S='Process,quantity,time,location,massconserved,Processnumber,ParentProcess,Subprocessnumbers'
F='From,to,quantity,time,location,Flownumberfrom,Flownumberto,ParentProcessFlowfrom,ParentProcessFlowto,Subprocessnumbersfrom,Subprocessnumbersto'
R='From_top,To_top,Processnumbersfromtop,Processnumberstotop,From_bottom,To_bottom,Processnumbersfrombottom,Processnumberstobottom,ratio'


def fixture(year):
    return {
        'stock': [S,f'A,0,{year},Global,1,0,0,nan',f'B,nan,{year},Global,1,1,0,nan',f'C,0,{year},Global,1,2,0,nan'],
        'flow': [F,f'A,Group,10,{year},Global,0,0,0,1,nan,1-2',f'A,C,0,{year},Global,0,2,0,0,nan,nan'],
        'stock_prior':[S],
        'flow_prior':[F,f'A,B,10,{year},Global,0,1,0,0,nan,nan'],
        'ratio':[R,'B,C,1,2,B,C,1,2,1'],
    }


class LegacyImportTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup); self.dir=Path(self.temp.name)
        for k,lines in fixture(2009).items():
            (self.dir/AL_FILES[k]).write_text('\n'.join(lines)+'\n',encoding='utf-8')

    def load(self,**kw): return import_aluminium(self.dir,model_unit='t',**kw)

    def test_raw_txt_import_legacy_zero_and_ratio_expansion(self):
        p=self.load(); c=compile_model(p,include_disabled_ratios=True)
        self.assertEqual(c.variable_ids,('S001','F000_001','F001_002'))
        self.assertEqual([v.id for v in p.variables if v.status==VariableStatus.STRUCTURAL_ZERO],['S000','S002','F000_002'])
        self.assertEqual(p.metadata['ratio_new_active_indices'],[8])
        self.assertEqual(c.linear_rows[0].numerator.coefficients,(0.,1.,0.))
        self.assertEqual(c.linear_rows[0].observed,10.)
        self.assertEqual(len(c.enabled_rows),4)
        self.assertFalse(c.ratio_rows[0].enabled)
        self.assertTrue(any(o.value==0 and o.status==ObservationStatus.DISABLED for o in p.observations))
        self.assertTrue(any(o.status==ObservationStatus.MISSING for o in p.observations))
        self.assertEqual(project_to_dict(project_from_dict(project_to_dict(p))),project_to_dict(p))

    def test_default_profile_fixed_noise_and_explicit_hierarchical_mode(self):
        self.assertEqual(ALUMINIUM_WANG_ARCHIVE.reference_noise_mode,'fixed')
        self.assertEqual(WOOD_ELEMENTTRACKER_ARCHIVE.reference_noise_mode,'fixed')
        self.assertEqual(ALUMINIUM_WANG_ARCHIVE.topology_rule.ratio_topology_policy,'legacy_expand_candidates')
        a=self.load(); b=self.load(noise_mode='hierarchical',ratios_enabled=True)
        self.assertTrue(all(n.distribution==NoiseDistribution.FIXED for n in a.resolved_parameters.noise_specifications))
        shared=[n for n in b.resolved_parameters.noise_specifications if n.scope=='shared']
        self.assertEqual(len(shared),1); self.assertEqual(len(shared[0].target_ids),3)
        self.assertAlmostEqual(shared[0].beta,.15); self.assertEqual(shared[0].alpha,4.)
        self.assertEqual(len(compile_model(b).ratio_rows),1)

    def test_duplicate_direct_flow_fails(self):
        path=self.dir/AL_FILES['flow']; path.write_text(path.read_text()+fixture(2009)['flow'][-1]+'\n')
        with self.assertRaisesRegex(ValueError,'duplicate direct input'): self.load()

    def test_wrong_period_fails(self):
        path=self.dir/AL_FILES['flow']; path.write_text(path.read_text().replace('2009','2021'))
        with self.assertRaisesRegex(ValueError,'expected Global, 2009'): self.load()

    @unittest.skipUnless(importlib.util.find_spec('openpyxl'),'optional Excel importer dependency not installed')
    def test_excel_import_and_no_cache_rejection(self):
        from openpyxl import Workbook
        w=Workbook(); w.remove(w.active)
        for k,lines in fixture(2021).items():
            s=w.create_sheet(WOOD_SHEETS[k]);
            for i,line in enumerate(lines):
                row=next(csv.reader([line])); s.append(row)
        path=self.dir/'wood.xlsx'; w.save(path)
        p=import_wood(path,model_unit='t'); c=compile_model(p)
        self.assertEqual(len(c.variable_ids),3); self.assertEqual(len(c.ratio_rows),1)
        self.assertEqual(c.priors[0].location,0.)
        w[WOOD_SHEETS['stock']]['B2']='=1+1'; w.save(path)
        with self.assertRaisesRegex(ValueError,'no cached value'): import_wood(path,model_unit='t')
