"""D09A Streamlit integration checks. No sampler calls."""
import importlib.util
from pathlib import Path
import unittest


@unittest.skipUnless(importlib.util.find_spec('streamlit') is not None, 'Streamlit unavailable')
class EditorUITests(unittest.TestCase):
    def start(self):
        from streamlit.testing.v1 import AppTest
        at=AppTest.from_file(str(Path(__file__).parents[1]/'app_v2.py'),default_timeout=30).run()
        self.assertFalse(at.exception,at.exception)
        return at

    def test_native_workspace_add_process_and_validate(self):
        at=self.start()
        self.assertEqual(len(at.session_state['v2_project'].processes),2)
        field=next(w for w in at.text_input if w.label=='Process name')
        field.set_value('Product')
        next(w for w in at.button if w.label=='Add process').click().run()
        self.assertFalse(at.exception,at.exception)
        self.assertEqual(len(at.session_state['v2_project'].processes),3)
        at.radio(key='workspace_page').set_value('Validation').run()
        next(w for w in at.button if w.label=='Validate for inference').click().run()
        self.assertFalse(at.exception,at.exception)
        self.assertIsNotNone(at.session_state['v2_validation'][1])

    def test_project_download_and_results_history(self):
        from core.project_archive import load_project_archive
        at=self.start()
        at.radio(key='workspace_page').set_value('Project').run()
        next(w for w in at.button if w.label=='Prepare project download').click().run()
        self.assertFalse(at.exception,at.exception)
        self.assertEqual(len(load_project_archive(at.session_state['v2_download']).project.variables),1)
        at.radio(key='workspace_page').set_value('Results history').run()
        self.assertFalse(at.exception,at.exception)
