"""ALAG as a Hugging Face ``Trainer`` callback.

    from alag.huggingface import ALAGCallback
    trainer = Trainer(..., args=TrainingArguments(..., report_to="none"),
                      callbacks=[ALAGCallback("my-group")])
"""

import os
import time

from transformers import TrainerCallback

from .logger import ALAG


def _rename(key):
    """``eval_loss`` -> ``eval/loss``, ``loss`` -> ``train/loss``, like other trackers."""
    for prefix in ("eval", "test"):
        if key.startswith(prefix + "_"):
            return f"{prefix}/{key[len(prefix) + 1:]}"
    return f"train/{key}"


class ALAGCallback(TrainerCallback):
    """Logs a ``Trainer``'s metrics, with its training arguments as the config.

    ``group`` defaults to the name of ``output_dir`` and ``experiment`` to
    ``run_name``, or the start time. Other keyword arguments go to
    :class:`alag.ALAG`. ``callback.logger`` is the ALAG logger once training starts.
    """

    def __init__(self, group=None, experiment=None, root="logs", **kwargs):
        self.group, self.experiment, self.root, self.kwargs = group, experiment, root, kwargs
        self.logger = None

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if self.logger is not None or not state.is_world_process_zero:
            return
        group = self.group or os.path.basename(os.path.normpath(args.output_dir or "")) or "transformers"
        name = self.experiment
        if not name and args.run_name and args.run_name != args.output_dir and "/" not in args.run_name:
            name = args.run_name
        config = {k: v for k, v in args.to_dict().items() if isinstance(v, (int, float, str, bool)) or v is None}
        model_config = getattr(model, "config", None)
        if model_config is not None and hasattr(model_config, "to_diff_dict"):
            config["model"] = {
                k: v for k, v in model_config.to_diff_dict().items() if isinstance(v, (int, float, str, bool))
            }
        self.logger = ALAG(
            group,
            name or time.strftime("%Y%m%d-%H%M%S"),
            root=self.root,
            config=config,
            total_steps=state.max_steps or None,
            **self.kwargs,
        )

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self.logger is None:
            return
        metrics = {
            _rename(k): v for k, v in (logs or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        if metrics:
            self.logger.log(metrics, step=state.global_step)

    def on_save(self, args, state, control, **kwargs):
        if self.logger is None:
            return
        folder = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if os.path.isdir(folder):
            self.logger.event("checkpoint saved", step=state.global_step, path=folder)

    def on_train_end(self, args, state, control, **kwargs):
        if self.logger is not None:
            self.logger.close()
