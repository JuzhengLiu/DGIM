"""Run the sixteen paired LSNet P20 fine-tunes on two parallel lanes per GPU."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.run_v28 import main
from tools.run_v30 import FineStudyQueue
from tools.study_selection import publish_selection


class P20Queue(FineStudyQueue):
    def stage_config(self, arm, stage, end):
        cfg = super().stage_config(arm, stage, end)
        cfg["DGIM"]["FINE_STUDY"].update(self.settings["arms"][arm["name"]].get("study", {}))
        return cfg

    def after_epoch(self, arm, tier, stage, epoch, checkpoint):
        publish_selection(self.root.parent, self.settings["selection"])


if __name__ == "__main__":
    main(P20Queue, "v31", __doc__)
