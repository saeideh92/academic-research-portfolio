# Estimating Cellular Network Delays in Finnish Railways

Estimation of Packet Replication (PR) mode delays from LTE radio measurements and train speed, with machine learning.

**Paper:** S. Mansouri, M. Shamekh, S. Indola, and P. Mähönen, "Estimating Cellular Network Delays in Finnish Railways: A Machine Learning Enhanced Approach," *2025 IEEE 36th Annual International Symposium on Personal, Indoor and Mobile Radio Communications (PIMRC)*. [DOI: 10.1109/PIMRC62392.2025.11274668](https://doi.org/10.1109/PIMRC62392.2025.11274668)

The same code was used for my M.Sc. thesis: [Machine Learning Modeling of Reliable Railway Communication: Generating Packet Replication Mode Delays](https://aaltodoc.aalto.fi/items/17db70cb-6e2c-4e9f-9fd7-bbcf89697c38), Aalto University, 2025.

## Method

Random Forest, XGBoost, LightGBM and CatBoost are trained on the PR measurements. The best model is then used to estimate the PR delays of the track that was measured in Best Quality (BQ) mode. The models are compared with RMSE, MAE, R², precision and recall.

## Notebook

There is one notebook for all delays: `notebooks/delay_prediction.ipynb`. The delay is chosen in the first cell:

```python
kpi = 'position'
```

| `kpi` | Delay | Critical delay | Best model | In the paper |
| --- | --- | --- | --- | --- |
| `'position'` | Position Report | 500 ms | Random Forest | Tables I–IV, Figs. 1, 4, 6 |
| `'ma'` | Movement Authority (MA) Request | 500 ms | XGBoost | Tables I–IV, Fig. 5 |
| `'tcp'` | TCP | 500 ms | Random Forest | Tables I–IV |
| `'http'` | HTTP | 1000 ms | Random Forest | Tables I–IV, Fig. 2 |
| `'dns'` | DNS | 500 ms | Random Forest | Tables I–IV, Figs. 3, 7 |

## Data

The data comes from the Finnish Digirail measurement campaign on the public LTE networks of three operators, called A, B and C here. About 2,000 km were measured in PR mode. The data is not included. The notebook uses these files:

- `celerway_0_data.csv`, `celerway_1_data.csv`, `celerway_2_data.csv`: radio measurements of the three operators
- `gnss_data.csv`: position and speed
- `ects_position_report_data.csv`, `ects_ma_request_data.csv`, `tcp_tcp_data.csv`, `http_http_data.csv`, `dns_dns_data.csv`: delays
- `lat_long_exclusion.xlsx` and `Junamääriä.xlsx` in the notebook folder: positions to leave out, and number of trains

## Running

```bash
pip install -r requirements.txt
jupyter lab
```

Set `data_dir` in the second code cell and run the cells in order.

## Citation

```bibtex
@inproceedings{mansouri2025railwaydelays,
  title={Estimating Cellular Network Delays in Finnish Railways: A Machine Learning Enhanced Approach},
  author={Mansouri, Saeideh and Shamekh, Mohamed and Indola, Simon and Mähönen, Petri},
  booktitle={2025 IEEE 36th Annual International Symposium on Personal, Indoor and Mobile Radio Communications (PIMRC)},
  year={2025},
  doi={10.1109/PIMRC62392.2025.11274668}
}
```
