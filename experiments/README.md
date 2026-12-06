# Experiments

Self-contained workspaces for tuning the preprocessing. Nothing in `src/` or
`tests/` imports them, and they add no dependencies or configuration outside
this directory.

| Workspace | Question |
|-----------|----------|
| [`frst/`](frst/README.md) | Which FRST settings best separate microbleeds from clutter? |
| [`inpainting/`](inpainting/README.md) | Which vessel detection strategy (axial or 3D Frangi) and how many in-plane dilation iterations should be used before inpainting? |

[`evaluate_mip.py`](evaluate_mip.py) is a standalone script. It evaluates every
trained experiment directory whose name contains `mIP` on its held-out test
split, reports the detected lesion clusters at student thresholds 0.0 and 0.5,
and names the experiment with the most detections at each threshold:

```shell
uv run python -m experiments.evaluate_mip --experiments-root /path/to/experiments
```

The inpainting workspace imports the scoring module of the FRST workspace, so
the workspaces are removed together: delete this whole `experiments/` directory.
Each workspace's tests run separately from the project's test gate, for example
`uv run pytest experiments --no-cov`.
