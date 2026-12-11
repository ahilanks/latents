Running the CPU forward/backward test on `T22` (`official_L` vs `C-B1`) to check activation and gradient norms across input scales; waiting for it to finish.
Running the pure-PyTorch CPU mirror (`cpu_mirror.py`) on `official_L` (after confirming `C-B1` reproduces `gradsrc_c1.txt` in 0.8s); waiting for `official_L` to finish.
Tracing exact intermediate activation and gradient norms through `ans` on CPU; waiting for the run to finish.
Running the CPU ablation across `W_in`, `draft0`, and `pad_dimension` variants (`test_fixes_cpu`); waiting for results.
Tracing intermediate activation and gradient norms in `rec` on CPU; waiting for the script to finish.
Testing `hp_bos`-anchored latent/draft slot initialization on CPU across seeds and `W_in` scales; waiting for results.
Sweeping `W_in` and `draft0` initialization scales across seeds on CPU to verify whether norm matching eliminates spikes in `jepa`, `rec`, and `ans`; waiting for completion.
Tracing `seed=2` in `ans` (`win=0.045, draft=1.4`) to see where its gradient jumps; waiting for completion.
Running the `force_first` vs `lat_prefix` ablation in `rec` on CPU; waiting for the remaining cases to finish.
Testing `h_mean` + `pad_dimension` anchor (`win=0.008`, `dpert=0.25`) across seeds 0–3 on CPU; waiting for results.
