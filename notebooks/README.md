# Notebooks

Exploratory Jupyter notebooks for research workflows. They are **not**
required to run the platform — everything here is also available through the
API/CLI.

- [`gradcam_walkthrough.ipynb`](gradcam_walkthrough.ipynb) — end-to-end demo:
  creates a synthetic smoke checkpoint, runs inference on a generated image,
  computes Grad-CAM, and renders the original/heatmap/overlay triptych. Runs
  on CPU in under a minute with no dataset downloads.

Notebooks are linted loosely (ruff `E402` ignored) and must never contain
real patient data or large outputs.
