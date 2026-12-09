"""Default entry point for BaMFA Studio v0.4; rerun native workspace each time."""
from pathlib import Path
from runpy import run_path

run_path(str(Path(__file__).with_name('app_v2.py')), run_name='__main__')
