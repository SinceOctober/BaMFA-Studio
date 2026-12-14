"""Presentation-only controls and explicit image export tests."""
import shutil
import subprocess
import unittest
from unittest.mock import patch
from core.demo_project import aluminium_demo
from core.display_labels import network_graph, render_network_image
from core.fingerprint import model_fingerprint


class NetworkExportTests(unittest.TestCase):
    def setUp(self):
        self.project = aluminium_demo()
        self.ids = [p.id for p in self.project.processes]

    def test_layout_is_presentation_only(self):
        before = model_fingerprint(self.project)
        graph, isolated = network_graph(self.project, self.ids, False, 28,
                                         direction='TB', canvas='Expanded', show_flow_labels=False)
        self.assertFalse(isolated)
        self.assertIn('rankdir=TB', graph.source)
        self.assertIn('fontsize=28', graph.source)
        self.assertNotIn('size="18,12"', graph.source)
        self.assertNotIn('label=F00', graph.source)
        self.assertEqual(graph.source.count(' -> '), 20)
        self.assertEqual(model_fingerprint(self.project), before)
        with self.assertRaises(ValueError):
            network_graph(self.project, self.ids, False, 100)
        with self.assertRaises(ValueError):
            network_graph(self.project, self.ids, False, 16, direction='invalid')

    @unittest.skipUnless(shutil.which('dot'), 'Optional Graphviz executable unavailable')
    def test_real_svg_and_png_export(self):
        graph, _ = network_graph(self.project, self.ids, False, 20, direction='TB')
        svg = render_network_image(graph, 'svg')
        self.assertIn(b'<svg', svg)
        self.assertIn(b'Primary aluminium supply', svg)
        self.assertTrue(render_network_image(graph, 'png').startswith(b'\x89PNG\r\n\x1a\n'))

    def test_missing_executable_and_timeout(self):
        graph, _ = network_graph(self.project, self.ids, False, 16)
        with patch('core.display_labels.subprocess.run', side_effect=FileNotFoundError):
            with self.assertRaisesRegex(RuntimeError, 'not installed'):
                render_network_image(graph, 'svg')
        with patch('core.display_labels.subprocess.run', side_effect=subprocess.TimeoutExpired('dot', 15)):
            with self.assertRaisesRegex(RuntimeError, 'timed out'):
                render_network_image(graph, 'png')
        with patch('core.display_labels.subprocess.run') as runner:
            with self.assertRaises(ValueError):
                render_network_image(graph, 'pdf')
            runner.assert_not_called()
