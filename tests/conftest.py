import sys
from pathlib import Path

# this lets the tests import the package when I run pytest from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
