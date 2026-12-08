# Benchmarking EV Charging Load Forecasting Methods

This repository benchmarks day-ahead EV charging load forecasts across charger aggregation levels in public and workplace charging environments. It includes data preparation, hyperparameter tuning, forecasting, and scripts to visualize forecast accuracy, peak errors, runtime, and permutation importance.

## Benchmark design

- Hourly load and covariates are aggregated over sampled groups of chargers. The default aggregation sizes are 15, 30, 45, 60, 75, and 90 chargers for both environments.
- The default task uses a 24-hour history and a 24-hour forecast horizon starting at 13:00. Data are split chronologically.
- Scalers are fitted on the training split of each realization. Future energy is withheld from model inputs. Configured calendar, weather, and price covariates are assumed available at forecast time.
- The model implementations include LSTM, GRU, TCN, CatBoost, XGBoost, TFT, Autoformer, TiDE, NHITS, DLinear, NLinear, and zero-shot Chronos2. The selections in the entry scripts determine which models run.

## Reference environment

Python 3.12.4 on Windows 10.

```text
autogluon.timeseries==1.6.1
catboost==1.2.10
codecarbon==3.2.9
darts==0.47.0
pyarrow==24.0.0
holidays==0.101
huggingface-hub==1.26.1
ipykernel==7.3.0
keras==3.15.1
keras-tcn==3.5.6
matplotlib==3.11.1
neuralforecast==3.2.0
numpy==2.4.6
optuna==4.9.0
pandas==2.3.3
pytorch-lightning==2.5.6
scikit-learn==1.9.0
scipy==1.15.3
seaborn==0.13.2
tensorflow==2.21.0
torch==2.13.0+cu126
xgboost==3.4.0
```

The last cell in the analysis notebook prints the Python and benchmark dependency versions for its active kernel. Chronos2 may need network access the first time its pretrained weights are loaded.

## Data

The benchmark reads local Parquet files at the following paths. If you have the raw CSVs, see [Prepare the datasets](#prepare-the-datasets) for the corresponding scripts and input layouts.

| Dataset tag | Expected path |
| --- | --- |
| `public` | `data_sets/EV_data/chinese_public_data_stations.parquet` |
| `work` | `data_sets/EV_data/dutch_data/dutch_data_stations.parquet` |

The loaders expect charger IDs in `CBID`, timestamps in `timestamp`, and the target in `energy`. Weather and price columns are read from the same files where available. See [the data loader](functions_ev_data.py) and [the benchmark configuration](train_models.py) for the date ranges and feature names. The shared forecasting data builder currently loads both datasets before the run or tuning selections are applied.

### Prepare the datasets

| Dataset | Script | Default input directory | Required inputs relative to that directory |
| --- | --- | --- | --- |
| Chinese public charging (`public`) | [`Chinese_data.py`](Chinese_data.py) | `data_sets/EV_data/chinese_public_data/` | `stations/charge_5min/<station_id>.csv`, `stations/station_information.csv`, `weather_central.csv`, `weather_wind_rain.csv` |
| Dutch workplace charging (`work`) | [`Dutch_data.py`](Dutch_data.py) | `data_sets/EV_data/dutch_data/` | `202410DatasetEVOfficeParking_v0.csv`, `open-meteo-52.06N5.13E10m.csv` |

`Chinese_data.py` filters stations by missing and zero charging volume, imputes five-minute observations, and aggregates them to hourly energy, price, and occupancy before joining station metadata and weather. If `stations/charge_5min_selected/` is present, the script reports how its selection compares with those reference files. `Dutch_data.py` reconstructs hourly energy from charging sessions and joins local weather.

Both scripts currently import `load_and_clean_weather_data`, which is missing from [`weather_price_data.py`](weather_price_data.py). Restore that helper before running the commands below, or use existing benchmark Parquet files.

**Use a working copy of the Chinese input data.** The current command-line entry point deletes excluded raw and imputed station CSVs after writing the Parquet file, even when `--delete-excluded` is omitted.

```bash
python Chinese_data.py
python Dutch_data.py
```

Both scripts accept `--data-dir` to override the input directory. The Chinese script writes its Parquet file to the parent of that directory, and the Dutch script writes its Parquet file inside that directory. If you use custom paths, place the generated files at the benchmark paths above or update the paths in `train_models.py` and in `main_results.py` for the signal characteristics plot.

### Data sources

- **Public charging (`public`)** uses the UrbanEV dataset from Li et al. (2026), *UrbanEV: An Open Benchmark Dataset for Urban Electric Vehicle Charging Demand Prediction*, published by Dryad. [Dataset DOI](https://doi.org/10.5061/dryad.np5hqc04z)
- **Workplace charging (`work`)** uses the dataset from de Bont et al. (2024), *Electric Vehicle Charging Session Data of Large Office Parking Lot*, published by 4TU.Centre for Research Data. [Dataset DOI](https://doi.org/10.4121/80ef3824-3f5d-4e45-8794-3b8791efbd13) ? [Dataset record](https://research.utwente.nl/en/datasets/electric-vehicle-charging-session-data-of-large-office-parking-lo/)
- **Weather covariates** use Patrick Zippenfenig's *Open-Meteo.com Weather API* (2023), credited under Creative Commons Attribution 4.0 International (CC BY 4.0). [Citation DOI](https://doi.org/10.5281/zenodo.7970649) ? [Open-Meteo](https://open-meteo.com/)

## Run the benchmark

Run these commands from the repository root so the relative input and output paths resolve correctly.

1. **Configure the run.** In [`train_models.py`](train_models.py), enable the desired entries in `model_configs` and set `datasets_to_run` and `models_to_run`. Review the aggregation levels and realization counts in `build_forecasting_data()`.
2. **Tune the selected models.** Set `datasets_to_tune` and `models_to_tune` in [`main_hyperparameter_tuning.py`](main_hyperparameter_tuning.py), then run `python main_hyperparameter_tuning.py`. The tuner saves parameters in `hyperparameter_tuning_results.txt`. You can reuse a matching cache if it covers every selected dataset, model, and aggregation level. Chronos2 uses fixed settings with fine-tuning disabled.
3. **Run forecasting.** Run `python train_models.py`. It loads saved hyperparameters and writes one `results/forecasting_results_<model>.json` per model, with results grouped by dataset.
4. **Plot forecast results.** Run `python main_results.py` to save PNGs under `results/`. The normalized RMSE figures rebuild scalers from the original benchmark data, so use the same preprocessing settings as the forecast run. Use `python main_results.py --signal-characteristics` for the signal characteristics plot alone.

### Permutation importance and runtime

Set `MODELS_TO_RUN` in [`permutation.py`](permutation.py) to select models for permutation analysis. This step refits the selected models using their saved hyperparameters.

```bash
python permutation.py
python main_results_2.py --plot permutation
python main_results_2.py --plot timing
```

The analysis writes `results/permutation_importance.csv`. The plotting commands save `results/permutation_importance.png` and `results/model_runtime.png`, respectively. The runtime plot uses the standard forecast JSON files.

## Source layout

| File | Role |
| --- | --- |
| [`Chinese_data.py`](Chinese_data.py), [`Dutch_data.py`](Dutch_data.py) | Convert raw charging and weather CSVs into hourly benchmark Parquet files |
| [`functions_ev_data.py`](functions_ev_data.py), [`training_datasets.py`](training_datasets.py), [`aggregation_creation.py`](aggregation_creation.py) | Load and align data, sample charger groups, split and scale inputs, and build forecasting sequences |
| [`train_models.py`](train_models.py), [`forecasting_factory.py`](forecasting_factory.py) | Configure, fit, evaluate, and save forecasts |
| [`main_hyperparameter_tuning.py`](main_hyperparameter_tuning.py) | Run tuning and populate the parameter cache |
| [`main_results.py`](main_results.py), [`main_results_2.py`](main_results_2.py), [`permutation.py`](permutation.py) | Generate benchmark figures and permutation results |

## License

The code is available under the [MIT License](LICENSE).
