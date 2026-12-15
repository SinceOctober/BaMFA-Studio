"""Pinned Streamlit integration gate; sampling must remain explicit."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec('streamlit') is not None, 'Streamlit unavailable')
class BatchUITests(unittest.TestCase):
    def test_batch_tables_noop_and_navigation(self):
        from streamlit.testing.v1 import AppTest
        from core.fingerprint import model_fingerprint
        with patch('core.inference.run_isolated') as run:
            app = AppTest.from_file(str(Path(__file__).parents[1]/'app.py'), default_timeout=30).run()
            app.button(key='load-aluminium-demo').click().run()
            fp = model_fingerprint(app.session_state['v2_project'])
            app.radio(key='workspace_page').set_value('Data & priors').run()
            for table in ('priors', 'observations', 'noise'):
                next(w for w in app.selectbox if w.label=='Parameter table').set_value(table).run()
                self.assertFalse(app.exception, app.exception)
                next(w for w in app.button if w.label=='Validate and apply table').click().run()
                self.assertFalse(app.exception, app.exception)
                self.assertFalse(app.error, [w.value for w in app.error])
                self.assertEqual(model_fingerprint(app.session_state['v2_project']), fp)
            app.radio(key='workspace_page').set_value('Validation').run()
            self.assertFalse(app.exception, app.exception)
            run.assert_not_called()
