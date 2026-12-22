# Local research quick start (macOS and Linux)

Download the source ZIP from [v0.5.0](https://github.com/SinceOctober/BaMFA-Studio/releases/tag/v0.5.0), extract it and open Terminal in that folder. Install Python 3.11 first if needed.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

For each subsequent session:

```bash
bash run-local.sh research
```

Open the local URL printed in Terminal. Confirm **Local research** on the Inference page. Keep Terminal open. Save the project before stopping with Ctrl+C. No Conda activation is required.

For optional Graphviz network export and experimental Windows instructions, see the [README](../README.md).
