import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training import Experiment
from src.config import load_default
from src.perf_monitor import PerfMonitor

def main():
    parser = argparse.ArgumentParser(description="Train")
    parser.add_argument(
        "-d",
        "--dataset_name",
        help="The name of the dataset to train on",
        choices=["lavdf", "avdeepfake1m"],
    )
    args = parser.parse_args()
    dataset = args.dataset_name
    cfg = load_default(dataset)
    # Measurement-only overrides. Unset variables leave the published defaults.
    if os.environ.get("AUVIRE_EPOCHS"):
        cfg["epochs"] = int(os.environ["AUVIRE_EPOCHS"])
    if os.environ.get("AUVIRE_WORKERS"):
        cfg["dataloader"]["workers"] = int(os.environ["AUVIRE_WORKERS"])
    if os.environ.get("AUVIRE_BATCH"):
        # Measurement-only override (smoke runs on a shared GPU). Unset means the
        # published batch size of 64.
        cfg["dataloader"]["batch_size"] = int(os.environ["AUVIRE_BATCH"])
    if os.environ.get("AUVIRE_SEED"):
        cfg["seeds"] = [int(os.environ["AUVIRE_SEED"])]
    if os.environ.get("AUVIRE_SOFT_CLS"):
        cfg["criterion"]["params"]["soft_classification"] = os.environ["AUVIRE_SOFT_CLS"].strip().lower() in {"1", "true", "yes", "on"}
    if os.environ.get("AUVIRE_SOFT_FLOOR"):
        cfg["criterion"]["params"]["soft_classification_floor"] = float(os.environ["AUVIRE_SOFT_FLOOR"])
    if os.environ.get("AUVIRE_GLR"):
        # N5 arm: cross-video listwise ranking weight (0 = off, published behaviour).
        cfg["criterion"]["params"]["global_rank"] = float(os.environ["AUVIRE_GLR"])
    if os.environ.get("AUVIRE_GLR_MARGIN"):
        cfg["criterion"]["params"]["global_rank_margin"] = float(os.environ["AUVIRE_GLR_MARGIN"])
    if os.environ.get("AUVIRE_GLR_K"):
        cfg["criterion"]["params"]["global_rank_k"] = int(os.environ["AUVIRE_GLR_K"])
    if os.environ.get("AUVIRE_MIL"):
        # N5-B arm: per-segment max supervision weight (0 = off).
        cfg["criterion"]["params"]["instance_max"] = float(os.environ["AUVIRE_MIL"])
    if os.environ.get("AUVIRE_IDROP"):
        # N5-C arm: instance-dropout probability (0 = off, published behaviour).
        cfg["criterion"]["params"]["instance_dropout"] = float(os.environ["AUVIRE_IDROP"])
    if os.environ.get("AUVIRE_IREPL"):
        # N5-C1 arm: counterfactual instance removal built from real frames.
        cfg["criterion"]["params"]["instance_replace"] = float(os.environ["AUVIRE_IREPL"])
    if os.environ.get("AUVIRE_MIL_IOU"):
        cfg["criterion"]["params"]["instance_iou"] = float(os.environ["AUVIRE_MIL_IOU"])
    if os.environ.get("AUVIRE_INIT_CKPT"):
        # Warm start from an existing checkpoint (post-hoc arms only).
        cfg["init_checkpoint"] = os.environ["AUVIRE_INIT_CKPT"]
    if os.environ.get("AUVIRE_LR"):
        # Post-hoc arms override the published lr; the 1e-3 default would destroy
        # warm-started weights (D7-B43: val 84.34 -> 81.65).
        cfg["optimization"]["lr"] = float(os.environ["AUVIRE_LR"])
    if os.environ.get("AUVIRE_KEEP_CKPT"):
        # Measurement-only override: keep the .pth after training so the arm can be
        # re-inspected offline. Does not change any training numerics.
        cfg["delete_ckpt"] = False
    folder = os.environ.get("AUVIRE_FOLDER", "ckpt")
    e = Experiment(cfg=cfg, folder=folder, print_config=False, job_info=False)
    if os.environ.get("AUVIRE_PERF") == "1":
        e.perf_monitor = PerfMonitor(
            enabled=True,
            interval=max(int(os.environ.get("AUVIRE_PERF_INTERVAL", "1")), 1),
            device=cfg["device"],
        )
    e.run()
    perf_out = os.environ.get("AUVIRE_PERF_OUT")
    monitor = getattr(e, "perf_monitor", None)
    if perf_out and monitor is not None:
        monitor.flush()
        os.makedirs(os.path.dirname(perf_out) or ".", exist_ok=True)
        with open(perf_out, "w", encoding="utf-8") as handle:
            json.dump(monitor.records, handle)


if __name__ == "__main__":
    main()
