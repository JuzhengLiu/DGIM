"""Complete pretraining and evaluation on both GPUs before either starts fine-tuning."""

from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tools.run_v28 import GroupedQueue, build_stage_config, main as run_queue
from tools.teacher_sweep import read_yaml


class SynchronizedQueue(GroupedQueue):
    def before_finetune(self):
        peer = f"gpu{1 - self.gpu}"
        snapshot = self.root.parent / peer / "state.yml"
        required = {f"pretrain/{name}" for group in self.settings[peer] for name in group}
        self.state.update(status="waiting_for_pretrains", active=[])
        self.save()
        self.log(f"Local pretraining complete. Waiting for all {peer} pretraining evaluations.")
        # run_group publishes each completed key atomically after the last score
        # and workbook. This also works if the peer is interrupted and restarted.
        while True:
            completed = read_yaml(snapshot)["completed"] if snapshot.exists() else {}
            if required.issubset(completed):
                self.log("All pretraining and evaluation complete across both GPUs. Fine-tuning released.")
                return
            time.sleep(5)


def main():
    run_queue(SynchronizedQueue, "v29", __doc__)


if __name__ == "__main__":
    main()
