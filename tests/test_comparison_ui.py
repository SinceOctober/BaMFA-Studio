"""Pinned Streamlit acceptance: explicit comparison run, no workspace mutation."""
import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec('streamlit') is not None,'Streamlit unavailable')
class ComparisonUITests(unittest.TestCase):
    def test_create_run_navigate_and_preserve_baseline(self):
        from streamlit.testing.v1 import AppTest
        from core import inference as inf
        from core.fingerprint import model_fingerprint
        from tests.test_inference_workspace import synthetic
        def simulated(p,cfg,previous,*,progress):
            return inf.assemble_run(p,cfg,synthetic(p,cfg),previous)
        with patch('core.inference.run_isolated',side_effect=simulated) as run:
            app=AppTest.from_file(str(Path(__file__).parents[1]/'app.py'),default_timeout=45).run()
            original=model_fingerprint(app.session_state['v2_project'])
            app.radio(key='workspace_page').set_value('Prior comparison').run()
            next(x for x in app.number_input if x.label=='Comparison draws per chain').set_value(20)
            next(x for x in app.number_input if x.label=='Comparison tuning per chain').set_value(20)
            next(x for x in app.button if x.label=='Create comparison').click().run()
            self.assertFalse(app.exception,app.exception); self.assertFalse(app.error,[x.value for x in app.error])
            run.assert_not_called()
            next(x for x in app.button if x.label=='Run selected scenario').click().run()
            self.assertFalse(app.exception,app.exception); self.assertFalse(app.error,[x.value for x in app.error])
            run.assert_called_once()
            self.assertIn('P1',app.session_state['prior_comparison']['records'])
            app.radio(key='workspace_page').set_value('Material system').run()
            app.radio(key='workspace_page').set_value('Prior comparison').run()
            self.assertFalse(app.exception,app.exception); self.assertFalse(app.error,[x.value for x in app.error])
            self.assertEqual(original,model_fingerprint(app.session_state['v2_project']))
            self.assertFalse(app.session_state['v2_project'].result_manifests)
            run.assert_called_once()
            scenario=next(x for x in app.selectbox if x.label=='Scenario')
            scenario.set_value('P2').run()
            run.side_effect=RuntimeError('synthetic comparison failure')
            next(x for x in app.button if x.label=='Run selected scenario').click().run()
            self.assertFalse(app.exception,app.exception)
            self.assertTrue(any('synthetic comparison failure' in x.value for x in app.error))
            self.assertEqual(set(app.session_state['prior_comparison']['records']),{'P1'})
            self.assertEqual(model_fingerprint(app.session_state['v2_project']),original)
