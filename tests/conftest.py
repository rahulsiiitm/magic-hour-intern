import sys
from pathlib import Path

# Ensure repository root is on sys.path for test runners and benchmark imports
repo_root = str(Path(__file__).resolve().parent.parent)
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

# Resolve potential cuDNN symbol collision on Windows early
try:
    import torch
    if torch.cuda.is_available():
        torch.cuda.init()
except Exception:
    pass
