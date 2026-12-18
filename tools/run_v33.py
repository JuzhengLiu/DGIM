"""Fine-tune four DINOv3-guided LSNet P20 matchers in parallel and evaluate every epoch."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.run_v28 import main
from tools.run_v31 import P20Queue

if __name__ == "__main__":
    main(P20Queue, "v33", __doc__)
