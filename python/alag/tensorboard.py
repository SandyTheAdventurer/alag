"""A stand-in for TensorBoard's ``SummaryWriter`` that logs with ALAG.

Change ``from torch.utils.tensorboard import SummaryWriter`` to
``from alag import SummaryWriter`` and the rest of the code stays the same.
"""

import os
import socket
import time
import warnings

from .logger import ALAG


def _split(log_dir):
    """``runs/sweep/lr-0.1`` -> root ``runs``, group ``sweep``, experiment ``lr-0.1``.

    The folder holding the run is its group, so ``runs/exp1`` is group ``runs``
    under the current folder, viewed with ``alag .``.
    """
    path = os.path.normpath(os.fspath(log_dir))
    experiment = os.path.basename(path)
    parent = os.path.dirname(path)
    group = os.path.basename(parent) or "runs"
    root = os.path.dirname(parent) or "."
    return root, group, experiment


class SummaryWriter:
    """Takes the same calls as ``torch.utils.tensorboard.SummaryWriter``.

    Extra keyword arguments, such as ``config=``, ``tags=`` or
    ``system_metrics=True``, go to :class:`alag.ALAG`. Calls ALAG has no
    equivalent for (audio, video, graphs, embeddings, meshes, PR curves) are
    skipped with one warning each.
    """

    def __init__(self, log_dir=None, comment="", purge_step=None, max_queue=10, flush_secs=120,
                 filename_suffix="", **kwargs):
        if log_dir is None:
            stamp = time.strftime("%b%d_%H-%M-%S")
            log_dir = os.path.join("runs", f"{stamp}_{socket.gethostname()}{comment}")
        self.log_dir = os.fspath(log_dir)
        root, group, experiment = _split(self.log_dir)
        kwargs.setdefault("resume", purge_step is not None)
        self.logger = ALAG(group, experiment, root=root, **kwargs)
        self._step = 0
        self._overlays = set()
        self._warned = set()

    # ---------- what TensorBoard calls the same ----------

    def get_logdir(self):
        return self.log_dir

    def _at(self, global_step):
        if global_step is not None:
            self._step = int(global_step)
        return self._step

    def add_scalar(self, tag, scalar_value, global_step=None, walltime=None, new_style=False,
                   double_precision=False):
        self.logger.log({tag: scalar_value}, step=self._at(global_step))

    def add_scalars(self, main_tag, tag_scalar_dict, global_step=None, walltime=None):
        """Each value becomes ``main_tag/name``, drawn together on one chart, as in TensorBoard."""
        names = {f"{main_tag}/{name}": value for name, value in tag_scalar_dict.items()}
        self.logger.log(names, step=self._at(global_step))
        key = (main_tag, tuple(sorted(names)))
        if len(names) > 1 and key not in self._overlays:
            self._overlays.add(key)
            self.logger.overlay(main_tag, *sorted(names))

    def add_histogram(self, tag, values, global_step=None, bins="tensorflow", walltime=None, max_bins=None):
        self.logger.log_histogram(tag, values, step=self._at(global_step), bins=max_bins or 64)

    def add_image(self, tag, img_tensor, global_step=None, walltime=None, dataformats="CHW"):
        self.logger.log_image(tag, img_tensor, step=self._at(global_step), dataformats=dataformats)

    def add_images(self, tag, img_tensor, global_step=None, walltime=None, dataformats="NCHW"):
        """A batch of images, laid out in a grid of up to 8 across."""
        import numpy as np

        if hasattr(img_tensor, "detach"):
            img_tensor = img_tensor.detach().cpu().float().numpy()
        batch = np.asarray(img_tensor)
        if dataformats.upper() == "NCHW":
            batch = batch.transpose(0, 2, 3, 1)
        elif dataformats.upper() != "NHWC":
            raise ValueError('dataformats must be "NCHW" or "NHWC"')
        n, h, w, c = batch.shape
        across = min(8, n)
        down = -(-n // across)
        grid = np.zeros((down * h, across * w, c), dtype=batch.dtype)
        for i in range(n):
            y, x = divmod(i, across)
            grid[y * h:(y + 1) * h, x * w:(x + 1) * w] = batch[i]
        self.logger.log_image(tag, grid, step=self._at(global_step), dataformats="HWC")

    def add_figure(self, tag, figure, global_step=None, close=True, walltime=None):
        figures = figure if isinstance(figure, (list, tuple)) else [figure]
        for i, fig in enumerate(figures):
            name = tag if len(figures) == 1 else f"{tag}/{i}"
            self.logger.log_image(name, fig, step=self._at(global_step))
            if close:
                import matplotlib.pyplot as plt

                plt.close(fig)

    def add_text(self, tag, text_string, global_step=None, walltime=None):
        """Shown in the run's Events tab as ``tag: text``."""
        self.logger.text(f"{tag}: {text_string}", step=self._at(global_step))

    def add_hparams(self, hparam_dict, metric_dict, hparam_domain_discrete=None, run_name=None,
                    global_step=None):
        """Settings go into the run's config, results are logged as metrics."""
        self.logger.add_config(hparam_dict)
        if metric_dict:
            self.logger.log(dict(metric_dict), step=self._at(global_step))

    def add_custom_scalars(self, layout):
        """``Multiline`` charts become overlays. ``Margin`` charts are skipped."""
        for charts in layout.values():
            for title, (kind, tags) in charts.items():
                if kind == "Multiline" and len(tags) > 1:
                    self.logger.overlay(title, *tags)

    def flush(self):
        self.logger.flush()

    def close(self):
        self.logger.close()

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        self.logger.__exit__(kind, value, tb)

    # ---------- what ALAG doesn't do ----------

    def _skip(self, name):
        if name not in self._warned:
            self._warned.add(name)
            warnings.warn(f"alag: SummaryWriter.{name} isn't supported; skipped", stacklevel=3)

    def add_audio(self, *args, **kwargs):
        self._skip("add_audio")

    def add_video(self, *args, **kwargs):
        self._skip("add_video")

    def add_graph(self, *args, **kwargs):
        self._skip("add_graph")

    def add_embedding(self, *args, **kwargs):
        self._skip("add_embedding")

    def add_mesh(self, *args, **kwargs):
        self._skip("add_mesh")

    def add_pr_curve(self, *args, **kwargs):
        self._skip("add_pr_curve")

    def add_pr_curve_raw(self, *args, **kwargs):
        self._skip("add_pr_curve_raw")

    def add_histogram_raw(self, *args, **kwargs):
        self._skip("add_histogram_raw")

    def add_onnx_graph(self, *args, **kwargs):
        self._skip("add_onnx_graph")
