"""Presentation aliases and directed network tests (no sampling)."""
import unittest
from dataclasses import replace
from core import editor as ed
from core.display_labels import workspace_labels, network_graph, process_label
from core.fingerprint import model_fingerprint
from core.project_archive import load_project_archive
from core import schema as s


class DisplayLabelsTests(unittest.TestCase):
    def test_new_process_and_flow_keep_internal_ids(self):
        p=ed.add_process(ed.new_project(),'P2')
        pid=p.processes[-1].id
        p=ed.add_variable(p,source='P1',target=pid)
        fid=p.variables[-1].id
        original=model_fingerprint(p)
        pa,va=workspace_labels(p)
        self.assertEqual(pa[pid],'P2'); self.assertEqual(va[fid],'F1')
        self.assertEqual(process_label(pid,{pid:'P2'},pa),'P2')
        dot,isolated=network_graph(p,pa,False,16)
        self.assertFalse(isolated)
        self.assertIn(f'P1 -> {pid} [label=F1',dot.source)
        self.assertIn(f'{pid} [label=P2]',dot.source)
        self.assertNotIn(f'label={pid}',dot.source)
        self.assertEqual(model_fingerprint(p),original)
        q=load_project_archive(ed.save_edited_project(p)).project
        self.assertEqual(workspace_labels(q),(pa,va)); self.assertEqual(model_fingerprint(q),original)
        self.assertEqual(q.variables[-1].target_process_id,pid)

    def test_isolated_and_filtered_nodes(self):
        p=ed.add_process(ed.new_project(),'Product'); pid=p.processes[-1].id
        dot,isolated=network_graph(p,[x.id for x in p.processes],False,20)
        self.assertEqual(isolated,(pid,)); self.assertIn('Product',dot.source)
        self.assertNotIn('size="8,4"',dot.source); self.assertIn('fontsize=20',dot.source)
        self.assertNotIn(f'P1 -> {pid}',dot.source)
        p=ed.add_variable(p,source='P1',target=pid,status='structural_zero')
        self.assertEqual(network_graph(p,[x.id for x in p.processes],False,16)[1],(pid,))
        self.assertEqual(network_graph(p,[x.id for x in p.processes],True,16)[1],())
        self.assertEqual(network_graph(p,[pid],True,16)[1],(pid,))

    def test_reserve_explicit_ids_and_keep_imported_ids(self):
        p=ed.add_process(ed.new_project(),'Product'); pid=p.processes[-1].id
        p=replace(p,processes=(*p.processes,s.Process('P2','Explicit ID')))
        pa,_=workspace_labels(p)
        self.assertEqual(pa['P2'],'P2'); self.assertEqual(pa[pid],'P3')
        p=replace(p,profile_id='imported-example')
        self.assertEqual(workspace_labels(p)[0][pid],pid)


if __name__=='__main__': unittest.main()
