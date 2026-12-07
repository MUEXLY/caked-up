# HPC data-volume kappa-recovery study

From the repository root, submit the complete pipeline with:

```bash
bash tests/ib_data_volume_sensitivity/submit_all.sh
```

The script submits `prepare.sbatch`, then one array for each benchmark
subdirectory, and finally `postprocess.sbatch`. The post-processing job has an
`afterok` dependency on all three arrays, so it runs only when every calibration
succeeds. It writes the combined recovery CSV and plot under
`results/ib_data_volume_sensitivity/seed_<seed>/`.

The three case arrays each use indices `0-27`: four data sizes, each crossed
with seven methods. The size is the outer index; methods within each size are:

1. Original-prior no orthogonality
2. Split-prior no projection
3. Legacy weighted orthogonality (`none`)
4. Split-prior \(\lambda=1\)
5. Split-prior \(\lambda=10\)
6. Split-prior \(\lambda=100\)
7. Split-prior \(\lambda=1000\)

The size order is 10/50, 20/65, 35/80, and 50/100 observations/simulations.
Array jobs request 16 CPUs and 16 GB; adjust the `#SBATCH` resource requests
in the case-specific `run.sbatch` files for the target cluster. The submit
script accepts optional arguments `seed`, `n_mcmc`, `burn_in`, and `n_chains`
in that order.
