"""ALAG as a PyTorch Lightning logger.

    from alag.lightning import ALAGLogger
    trainer = Trainer(logger=ALAGLogger("my-group", "my-experiment"))
"""

import time
from argparse import Namespace

try:
    from lightning.pytorch.loggers.logger import Logger, rank_zero_experiment
    from lightning.pytorch.utilities import rank_zero_only
except ImportError:
    from pytorch_lightning.loggers.logger import Logger, rank_zero_experiment
    from pytorch_lightning.utilities import rank_zero_only

from .logger import ALAG


class ALAGLogger(Logger):
    """Logs metrics and hyperparameters from a Lightning ``Trainer``.

    ``experiment`` defaults to the time the run starts. Other keyword
    arguments, such as ``tags=`` or ``system_metrics=True``, go to
    :class:`alag.ALAG`. ``logger.experiment`` is the ALAG logger itself, for
    samples, images and events.
    """

    def __init__(self, group, experiment=None, root="logs", **kwargs):
        super().__init__()
        self._group = group
        self._name = experiment or time.strftime("%Y%m%d-%H%M%S")
        self._root = root
        self._kwargs = kwargs
        self._config = {}
        self._alag = None

    @property
    def name(self):
        return self._group

    @property
    def version(self):
        return self._alag.experiment if self._alag is not None else self._name

    @property
    def save_dir(self):
        return self._root

    @property
    def root_dir(self):
        return self._root

    @property
    @rank_zero_experiment
    def experiment(self):
        if self._alag is None:
            self._alag = ALAG(self._group, self._name, root=self._root, config=self._config or None, **self._kwargs)
        return self._alag

    @rank_zero_only
    def log_hyperparams(self, params, *args, **kwargs):
        if isinstance(params, Namespace):
            params = vars(params)
        params = dict(params or {})
        if self._alag is None:
            self._config.update(params)
        else:
            self._alag.add_config(params)

    @rank_zero_only
    def log_metrics(self, metrics, step=None):
        self.experiment.log(dict(metrics), step=step)

    @rank_zero_only
    def finalize(self, status):
        if self._alag is None:
            return
        if status == "failed" and self._alag._failure is None:
            self._alag._failure = "Lightning reported that training failed"
        self._alag.close()
