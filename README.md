# Is Shorter Always Better? Difficulty-Aware Path Selection for Concise Self-Training

Final project, Advanced NLP, IT University of Copenhagen: Charlotte Porsch, Martin Dieselhorst, Jannik Matthiesen, Max Knopp.

## Reproduce the figures and tables

All sampled training paths (`data/generations/`) and model outputs (`results/`) are included, so this runs on a laptop in about a minute:

```bash
pip install numpy regex matplotlib
python analysis/make_tables.py       # all tables -> analysis/tables/
python analysis/make_figures.py      # Figures 2-6 -> analysis/figures/
python analysis/appendix_checks.py   # numbers in Appendix F
```

## Rerun the experiments

Requires a SLURM cluster with 24 GB GPUs (sampling, evaluation) and 80 GB GPUs (training). Set the partitions, GPU types and Python module in `slurm/` to match yours; the defaults are for the ITU cluster.

1. Request access to [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) and save a Hugging Face token in `~/.cache/huggingface/token`.
2. Build the environment, download the models and create the MATH-4.5k test set:
   ```bash
   mkdir -p logs && sbatch slurm/setup.slurm
   ```
3. Submit all training and evaluation jobs. Existing outputs are skipped, so delete `results/` first, and `data/generations/` to also redo the sampling:
   ```bash
   DRY=1 bash slurm/submit_all.sh   # print the jobs
   bash slurm/submit_all.sh
   ```
4. Run the analysis scripts above.

## Credits

`src/` is adapted from [concise-reasoning](https://github.com/TergelMunkhbat/concise-reasoning) (Munkhbat et al., 2025; MIT, see `src/LICENSE`). The problems are from MATH (Hendrycks et al., 2021; MIT). The Llama samples and outputs were generated with Llama 3.2 and fall under its [license](https://www.llama.com/llama3_2/license/). Built with Llama.
