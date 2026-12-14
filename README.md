# InfoPlatoon

Python simulation for *Information-Aware Distributed Predictive Control for Heterogeneous Vehicle Platoons over Intermittent V2V Networks*.

The simulator runs seven heterogeneous followers at 0.1 s intervals with a 20-step prediction horizon. It uses EKF feedback, prediction error bounds, information-aware neighbor weights, terminal certificates and persistent plan recovery.

## Run one episode

Tested with Python 3.11 on Linux. Run from the repository root and choose a new output directory for each episode.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python main.py --out runs/example
```

The default runs 79 steps with TPF, precision weighting, the combined scenario and seed 50117. The simulation writes trajectories and diagnostic logs under the requested directory. The solver uses CasADi and IPOPT.

| Option | Choices |
| --- | --- |
| --topology | PF, PFL, TPF, TPLF |
| --weights | precision, fixed |
| --condition | B4 for a varying leader speed, A0 for communication impairment, B4_A0 for both |
| --seed | Integer random seed |

## Implementation

- `observer.py`, `feedback.py` and `remote_tube.py` propagate state estimates and error bounds.
- `weights.py` computes precision weights from prediction revisions and information age.
- `online.py` coordinates terminal references. `tightened.py` implements local constraints.
- `certificate.py`, `execution.py` and `persistent_plan_manager.py` validate and recover plans.

## Attribution

The vehicle model, parameter values and platoon topology conventions build on Yang Zheng, Shengbo Eben Li, Keqiang Li, Francesco Borrelli and J. Karl Hedrick, “Distributed Model Predictive Control for Heterogeneous Vehicle Platoons Under Unidirectional Topologies,” IEEE Transactions on Control Systems Technology, 25(3), 899–910, 2017. Vehicle parameters in `config/vehicles.json` were converted from the accompanying MATLAB project's `PlatoonParameter.mat`.
