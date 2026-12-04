"""Optional Weights & Biases logging. Active only if WANDB_API_KEY is set in unlearning_experiment/.env.
Only metric numbers and hyperparameters are sent: no host name, paths, git, source code, console output or generated text.
Any W&B failure is ignored, so it can never stop or corrupt a training run."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_env():
    p = ROOT / ".env"
    if not p.exists(): return {}
    out = {}
    for l in p.read_text(encoding="utf-8-sig").splitlines():
        if "=" in l and not l.strip().startswith("#"):
            k, v = l.split("=", 1); out[k.strip()] = v.strip().strip("'\"")
    return out


class WB:
    def __init__(self, name, config, group):
        self.run = None
        env = read_env()
        key = env.get("WANDB_API_KEY") or os.environ.get("WANDB_API_KEY")
        if not key:
            print("W&B: off (no WANDB_API_KEY in .env)", flush=True); return
        try:
            import wandb
            os.environ["WANDB_API_KEY"] = key
            self.run = wandb.init(project=env.get("WANDB_PROJECT") or "grpo-unlearning", entity=env.get("WANDB_ENTITY") or None, name=name, group=group, config=config, dir=str(ROOT / "results"),
                                  settings=wandb.Settings(x_disable_meta=True, disable_git=True, save_code=False, disable_code=True, disable_job_creation=True, console="off", x_save_requirements=False, x_disable_machine_info=True, host="local"))
            self.define()
            print(f"W&B: LIVE at {self.run.url}", flush=True)
        except Exception as e:
            print(f"W&B: disabled ({type(e).__name__})", flush=True); self.run = None

    def define(self):
        # each section has its own x-axis, so train and val curves line up by step
        for pre, ax in (("grpo", "step"), ("grpo_val", "step"), ("sft", "step"), ("sft_val", "epoch"), ("ref", "step")):
            self.run.define_metric(f"{pre}/{ax}"); self.run.define_metric(f"{pre}/*", step_metric=f"{pre}/{ax}")

    def log(self, pre, rec, ax):
        if self.run is None: return
        try: self.run.log({f"{pre}/{k}": v for k, v in rec.items() if isinstance(v, (int, float)) and not isinstance(v, bool)} | {f"{pre}/{ax}": rec[ax]})
        except Exception: pass

    def done(self):
        if self.run is not None:
            try: self.run.finish()
            except Exception: pass
