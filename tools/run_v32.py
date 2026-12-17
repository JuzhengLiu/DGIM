"""Run the 16 D13 geometry variants and report the best of all eight epochs."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.run_v28 import main
from tools.run_v31 import P20Queue

if __name__ == "__main__":
    main(P20Queue, "v32", __doc__)
