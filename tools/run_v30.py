"""Fine-tune the eight LSNet variants in two parallel pairs on each GPU."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tools.run_v22 import FullQueue, spec
from tools.run_v28 import build_stage_config as grouped_config, main as run_queue


def build_stage_config(settings, name, stage, epochs):
    config = grouped_config(settings, name, stage, epochs)
    config["DGIM"]["FINE_STUDY"] = {**settings["fine_study"], "MODE": name}
    return config


def parent_checkpoint(directory, epoch):
    # A portable A3 directory only needs to contain the requested epochs.
    matches = list(Path(directory).glob(f"epoch={epoch:03d}-step=*.ckpt"))
    if len(matches) != 1:
        raise ValueError(f"Expected one A3 P{epoch} checkpoint under {directory}, found {len(matches)}")
    return matches[0]


class FineStudyQueue(FullQueue):
    def stage_config(self, arm, stage, end):
        return build_stage_config(self.settings, arm["name"], stage, end)

    def finetune(self, name):
        options = self.settings["arms"][name]
        parent = parent_checkpoint(self.paths["v30_lsnet_pretrain_dir"], options["parent_epoch"])
        self.log(f"{name} starting from {parent}")
        arm = spec(self.settings, name, options["batch"])
        # Queue.stage loads the parent once, then resumes from this arm's own
        # archive after each epoch, publishing the GPU-local evaluation first.
        return self.stage(arm, "full", "finetune", parent)

    def run_group(self, group):
        completed, failures = self.state["completed"], self.state["failures"]
        pending = {f"finetune/{name}": name for name in group if f"finetune/{name}" not in completed}
        if not pending:
            return
        self.state.update(status="running", active=list(pending))
        for key in pending:
            failures.pop(key, None)
        self.save()
        # Only the coordinator writes state. A failed arm leaves the other
        # worker and all remaining groups eligible to finish normally.
        with ThreadPoolExecutor(max_workers=len(pending)) as pool:
            jobs = {pool.submit(self.finetune, name): key for key, name in pending.items()}
            for job in as_completed(jobs):
                key = jobs[job]
                self.state["active"].remove(key)
                try:
                    completed[key] = str(job.result())
                except Exception as error:
                    failures[key] = f"{type(error).__name__}: {error}"
                    self.log(f"{key} failed: {failures[key]}")
                self.save()

    def run_stages(self):
        try:
            for group in self.settings[f"gpu{self.gpu}"]:
                self.run_group(group)
        except (Exception, KeyboardInterrupt):
            self.state["status"] = "interrupted"
            self.save()
            raise
        failures = self.state["failures"]
        self.state.update(status="failed" if failures else "complete", active=None)
        self.save()
        if failures:
            raise RuntimeError(f"Retry incomplete arms in this study: {', '.join(failures)}")
        self.log("All LSNet fine-tunes and per-epoch evaluations on this GPU are complete.")


if __name__ == "__main__":
    run_queue(FineStudyQueue, "v30", __doc__)
