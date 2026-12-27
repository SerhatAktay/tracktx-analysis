# TrackTx: analysis code

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25191554.svg)](https://doi.org/10.5281/zenodo.25191554)

Code that takes the output of the TrackTx pipeline for the nine public run-on datasets and rebuilds the analysis tables of the TrackTx paper. No data are stored here: running the code rebuilds them.

TrackTx (the Nextflow pipeline) lives at https://github.com/serhataktay/tracktx. This repository holds what the paper adds on top of it: the run configuration of every dataset, the analysis of the pipeline output and the robustness checks.

## Rebuild

1. **Environment.** `conda env create -f environment.yml && conda activate tracktx-analysis`. Nextflow and Docker are needed for step 3. `bedtools`, `samtools` and `liftOver` must be on PATH; the robustness check also needs `bedGraphToBigWig`.
2. **Reads.** Each sample sheet in `config/tracktx_runs/samplesheets/` lists the SRA or ENA run accessions (GEO accessions in `config/datasets_manifest.tsv`). TrackTx downloads them.
3. **TrackTx runs.** One run per dataset with a parameter file in `config/tracktx_runs/params/`, for example `./run_pipeline.sh --params-file params/human_K562_vihervaara2017.yaml` from a TrackTx checkout (copy the parameter files and sample sheets into its `params/` and `samplesheets/` folders). The paper used TrackTx commit 78bde5d, which is release 1.5.0 with the requirement that paired peaks have divergent strand orientation. Outputs go to one folder per dataset below one results folder. (The Arabidopsis run was launched under the former file name arabidopsis_leaf_liu2019.yaml.)
4. **Analysis.** `./run_all.sh /path/to/tracktx/results [first_step]` writes tables and diagnostic plots to `results/` (`OUT` changes the folder). The two compute cost steps need the FASTQ files (`00_sra_cache`) and the logs of every run; set `SKIP_COST=1` to leave them out when you do not have these. Set `NEXTFLOW_LOGS='dir1 dir2'` (folders with the `.nextflow.log*` files of all attempts) to also rebuild the CPU cost of resumed runs.
5. **Robustness check.** `TRACKTX_RESULTS=/path/to/tracktx/results scripts/1_qc/run_robustness.sh` (duplicates and multimapping reads). It is not part of `run_all.sh`; run `scripts/7_tables/collect_tables.py` again afterwards.

Self-test without real data: `python3 -I tests/test_synthetic.py` (planted-truth checks) and `python3 -I tests/test_cache.py` (reuse of intermediates).

## Layout

| Path | Content |
|---|---|
| `config/` | dataset manifest, ortholog tables, chaperone families; `tracktx_runs/` holds the TrackTx parameter files and sample sheets |
| `scripts/0_cohort` | compute cost and ortholog tables |
| `scripts/1_qc` | library, replicate and spike-in quality; robustness check |
| `scripts/2_expression` | differential expression and normalization |
| `scripts/3_pausing` | pausing and baseline architecture |
| `scripts/4_enhancers` | enhancers, clusters, heat shock elements, locus selection |
| `scripts/5_cross_species` | agreement between datasets |
| `scripts/6_profiles` | per-gene calls and signal matrices |
| `scripts/7_tables` | collects the tables of the paper into `results/tables/supplement/` |
| `scripts/lib` | shared code |
| `scripts/8_extensions` | held-out enhancer profiles, HSF tests and contrasts behind the main figures |
| `scripts/9_comparison` | TrackTx against PINTS on the same alignments |
| `tests/` | synthetic-data tests |
| `FIGURE_MAP.md` | which analysis scripts lie behind each figure |

## Not included

Raw reads, alignments, tracks and result tables are large and are produced by the steps above (`results/` is git-ignored). Reference genomes and annotations are fetched by TrackTx. The source papers are not redistributed.

## Citation

Please cite this code through [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button). Archived on Zenodo: every release has its own DOI, and [10.5281/zenodo.25191554](https://doi.org/10.5281/zenodo.25191554) always points to the latest version.

## License

MIT (see `LICENSE`).

## Two analyses run after run_all.sh

Both read the outputs of `run_all.sh` and write to `results/figure_data/`:

```
python3 scripts/4_enhancers/external_h3k27ac.py --results <pipeline results>
python3 scripts/4_enhancers/tuning_sweep.py --results <pipeline results> --cache <local folder>
```

`tuning_sweep.py` calls the TrackTx detector: clone TrackTx next to this repository or set `TRACKTX_DETECTOR`. It needs `pyliftover` and `pyBigWig`.

## Comparison with PINTS

After the two analyses above:

```
pip install -r scripts/9_comparison/requirements.txt
scripts/9_comparison/run_comparison.sh <pipeline results>
```

It downloads the public K562 GRO-cap data, runs PINTS on the pipeline's alignments and writes the scores, the strand-shift control and the replicate tables to `results/comparison/results/`. Run times are measured separately with `scripts/9_comparison/timing_clean.py --full --full-pints`, on an otherwise idle computer.
