# 018 - A notebooks/ directory holding one Colab notebook
Date: 2026-12-20
Decision: Add notebooks/colab_pilot.ipynb (clone, install, mount Drive, prepare data, run the M3 gate on GPU, plot the loss curves) and configs/pilot_gpu.json, which runs the gate at the full seq_len of 512; the pilot config gains a "device" field defaulting to "auto".
Why: SPEC section 6 makes free Colab the tier-1 compute and requires checkpointing to Drive, so the project needs a reproducible way to start a session there; the repo layout in SPEC section 1 lists the source directories but does not forbid others, and this adds no dependency (matplotlib and google.colab exist only inside the notebook, never in the package).
Alternative rejected: Pasting setup commands into the README, which drifts from the code and cannot be run as-is; committing outputs with the notebook, which would put run artifacts in git.
