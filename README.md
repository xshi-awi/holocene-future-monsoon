Analysis code for the paper "The Holocene is not an analog for future monsoon
timing and extremes" (manuscript in preparation). The scripts compute monsoon
onset and withdrawal, daily rainfall extremes and the moisture budget from the
AWIESM2 transient Holocene simulation (8.3 ka to 0 ka) and its historical,
SSP2-4.5 and SSP5-8.5 continuations to 2100. They also make the figures and
tables of the paper.

The code was run with Python 3.10, the packages in requirements.txt and CDO
2.0.5. The shell scripts are SLURM jobs for the DKRZ system Levante, so put
your own account where their SBATCH lines say YOUR_ACCOUNT.

The input data are on Zenodo, https://doi.org/10.5281/zenodo.25227209. Put the
NetCDF files into a folder data_zenodo in the repository root, or set ET_PR_DIR
to their folder, and unzip the three zip archives in the repository root. The
archives hold the moisture budget climatologies and small input tables, among
them the West African grid table xval/wam_box_daily.npz. The record keeps daily
precipitation only at the 5177 grid cells used here, rounded to 10 significant
bits, so a few yearly onset and withdrawal dates differ slightly from the paper.

The scripts read the record by default (ET_PR_SOURCE=zenodo). To start from the
full model output at DKRZ, set ET_PR_SOURCE=raw and the folders
ET_HOLO_ECHAM_DIR, ET_SSP_EXPDIR and ET_STAGING. The model comparison in
multimodel also needs ET_CMIP6_ROOT, and remaking the thresholds in data_ens
needs ET_ICDC_ROOT. Holocene files use model years, where model year 1500 is
8.3 ka and 9800 is 0 ka.

Each script runs from its own folder. With the Zenodo record the order is
data_unified (run_prepass.sh, then run_fused.sh), data_regdef, tab_coherence and
data_trend, data_ens and tab_ens, tab_ext, data_mb and tab_mech, tab_range and
multimodel, and last run_figures_tables.sh for all figures and tables. From the
raw output, first run the extraction scripts make_aprt.sh, ssp_convert.sh,
forcing_series.sh, forcing_monthly.sh, ssp_fields.sh, ssp_mon_echam.sh,
tglob_ssp.sh, run_toa.sh, century_fields.sh and holo_windows.sh.

The code is under the MIT licence, and the data on Zenodo under CC BY 4.0.
