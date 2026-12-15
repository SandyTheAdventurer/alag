"""ALAG as a Keras callback.

    from alag.keras import ALAGCallback
    model.fit(x, y, epochs=10, callbacks=[ALAGCallback("my-group", "my-experiment")])
"""

try:
    import keras
except ImportError:
    from tensorflow import keras

from .logger import ALAG


def _rename(key):
    """``val_loss`` -> ``val/loss``, ``loss`` -> ``train/loss``."""
    return f"val/{key[4:]}" if key.startswith("val_") else f"train/{key}"


class ALAGCallback(keras.callbacks.Callback):
    """Logs ``fit``'s metrics after every epoch, or every ``log_every`` batches too.

    Steps are epochs, or batches when ``log_every`` is set. Other keyword
    arguments, such as ``config=``, go to :class:`alag.ALAG`.
    ``callback.logger`` is the ALAG logger once training starts.
    """

    def __init__(self, group, experiment="keras", root="logs", log_every=None, **kwargs):
        super().__init__()
        self.group, self.experiment_name, self.root = group, experiment, root
        self.log_every, self.kwargs = log_every, kwargs
        self.logger = None
        self._batches = 0

    def on_train_begin(self, logs=None):
        if self.logger is not None:
            return
        params = getattr(self, "params", None) or {}
        kwargs = dict(self.kwargs)
        epochs, steps = params.get("epochs"), params.get("steps")
        if "total_steps" not in kwargs and epochs:
            kwargs["total_steps"] = epochs * steps if self.log_every and steps else epochs
        self.logger = ALAG(self.group, self.experiment_name, root=self.root, **kwargs)

    def _log(self, logs, step):
        metrics = {
            _rename(k): float(v) for k, v in (logs or {}).items() if isinstance(v, (int, float)) or hasattr(v, "__float__")
        }
        if metrics and self.logger is not None:
            self.logger.log(metrics, step=step)

    def on_train_batch_end(self, batch, logs=None):
        self._batches += 1
        if self.log_every and self._batches % self.log_every == 0:
            self._log(logs, self._batches)

    def on_epoch_end(self, epoch, logs=None):
        self._log(logs, self._batches if self.log_every else epoch + 1)

    def on_train_end(self, logs=None):
        if self.logger is not None:
            self.logger.close()
