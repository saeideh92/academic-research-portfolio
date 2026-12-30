# Rare High-Delay Events with Multi-Operator Packet Replication

Code for the analysis of rare high delays in packet replication (PR) mode, measured on Finnish railways.

**Paper:** S. Mansouri and P. Mähönen, "Rare High-Delay Events with Multi-Operator Packet Replication: An Analysis of Field Measurements on Finnish Railways," arXiv:2612.44005, 2026. [https://arxiv.org/abs/2612.44005](https://arxiv.org/abs/2612.44005)

## Notebooks

| Notebook | Content | In the paper |
| --- | --- | --- |
| `00_prepare_data.ipynb` | Joins radio, GNSS and delay measurements | |
| `01_delay_statistics.ipynb` | Delay statistics and temporal clusters | Tables 1–3, 23 |
| `02_radio_conditions.ipynb` | Radio conditions and high delays | Tables 4–6, 18 |
| `03_spatial_analysis.ipynb` | Hotspots, outages and track segments | Tables 7–11 |
| `04_operator_dependence.ipynb` | Dependence between the operators, cell sharing | Tables 13–17, 22 |
| `05_delay_by_radio_state.ipynb` | Delay by radio state and region | Tables 12, 21 |
| `06_machine_learning.ipynb` | Machine learning (takes several hours) | Table 24 |
| `07_site_density.ipynb` | Serving-site density | Tables 19, 20 |
| `08_ml_figures.ipynb` | Machine learning figures | Figs. 2–8 |

The common functions are in `digirail_common.py` and `ml_functions.py`. The operators are called A, B and C, as in the paper.

## Data

The data comes from the Finnish Digirail measurement campaign and is not included. The notebooks use these CSV files:

- `celerway_0_data.csv`, `celerway_1_data.csv`, `celerway_2_data.csv`: radio measurements of the three operators
- `gnss_data.csv`: position and speed
- `ects_position_report_data.csv`, `ects_ma_request_data.csv`, `tcp_tcp_data.csv`, `http_http_data.csv`, `dns_dns_data.csv`: delays

## Running

```bash
pip install -r requirements.txt
jupyter lab
```

Set `DATA_DIR` in `digirail_common.py` and run the notebooks in order. The results are saved in `output/`.
