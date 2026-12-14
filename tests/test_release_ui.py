"""Default-entrypoint and inference UI tests with injected synthetic results."""
import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec('streamlit') is not None,'Streamlit unavailable')
class ReleaseUITests(unittest.TestCase):
    def start(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(Path(__file__).parents[1]/'app.py'),default_timeout=30).run()
        self.assertFalse(app.exception,app.exception)
        return app

    def test_display_settings_do_not_change_model_or_start_sampler(self):
        from core.fingerprint import model_fingerprint
        with patch('core.inference.run_isolated') as run:
            app=self.start()
            initial=model_fingerprint(app.session_state['v2_project'])
            app.selectbox(key='workspace_text_size').set_value('Extra large').run()
            self.assertFalse(app.exception,app.exception)
            self.assertEqual(initial,model_fingerprint(app.session_state['v2_project']))
            app.radio(key='workspace_page').set_value('Inference').run()
            self.assertFalse(app.exception,app.exception)
            run.assert_not_called()

    def test_explicit_inference_result_display_and_failure(self):
        from core import inference as inf
        from tests.test_inference_workspace import synthetic
        def simulated(p,cfg,previous,*,progress):
            total=cfg.chains*(cfg.tune_per_chain+cfg.draws_per_chain)
            progress({'stage':'Preparing model','completed':0,'total':total,'elapsed':0,'remaining_limit':300})
            progress({'stage':'Sampling','completed':total//2,'total':total,'elapsed':2,'remaining_limit':298,'estimated_sampling_remaining':2})
            result=inf.assemble_run(p,cfg,synthetic(p,cfg),previous)
            progress({'stage':'Complete','completed':total,'total':total,'elapsed':4,'remaining_limit':296})
            return result
        app=self.start(); app.radio(key='workspace_page').set_value('Inference').run()
        for label in ('Tuning iterations per chain','Retained draws per chain'):
            next(x for x in app.number_input if x.label==label).set_value(20)
        with patch('core.inference.run_isolated',side_effect=simulated) as run:
            next(x for x in app.button if x.label=='Run inference').click().run()
            run.assert_called_once()
        self.assertFalse(app.exception,app.exception); self.assertFalse(app.error,[x.value for x in app.error])
        self.assertEqual(len(app.session_state['v2_project'].result_manifests),1)
        self.assertFalse(any('Complete results ZIP unavailable' in x.value for x in app.warning),[x.value for x in app.warning])
        rid=app.session_state['v2_project'].result_manifests[0].id
        # AppTest serialises widgets after the page function returns. Labels
        # must remain identical to the original displayed options.
        selector=app.multiselect(key='interval-'+rid)
        self.assertTrue(selector.value)
        self.assertTrue(all(selector.format_func(v) in selector.options for v in selector.value))
        self.assertEqual(len(selector.indices),len(selector.value))
        app.radio(key='workspace_page').set_value('Results history').run()
        selector=app.multiselect(key='interval-'+rid)
        self.assertTrue(all(selector.format_func(v) in selector.options for v in selector.value))
        self.assertFalse(app.exception,app.exception); self.assertFalse(app.error,[x.value for x in app.error])
        app.radio(key='workspace_page').set_value('Inference').run()
        with patch('core.inference.run_isolated',side_effect=RuntimeError('synthetic failure')):
            next(x for x in app.button if x.label=='Run inference').click().run()
        self.assertFalse(app.exception,app.exception)
        self.assertTrue(any('synthetic failure' in x.value for x in app.error))
        self.assertEqual(len(app.session_state['v2_project'].result_manifests),1)

    def test_load_original_aluminium_example(self):
        from core.demo_project import aluminium_demo
        from core.fingerprint import model_fingerprint
        with patch('core.inference.run_isolated') as run:
            app=self.start()
            app.button(key='load-aluminium-demo').click().run()
            self.assertFalse(app.exception,app.exception)
            project=app.session_state['v2_project']
            self.assertEqual(model_fingerprint(project),model_fingerprint(aluminium_demo()))
            self.assertEqual(app.radio(key='workspace_page').value,'Material system')
            self.assertIsNone(app.session_state['v2_archive'])
            run.assert_not_called()
