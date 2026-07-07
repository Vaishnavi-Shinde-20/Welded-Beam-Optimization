# Welded Beam Design Optimization (Hybrid SMPSO–NSGA-II)

Python 3.10+ recommended.

## Setup

1) Create venv and install deps
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2) Run GUI
```
python -m app.main
```

Objectives: minimize fabrication cost, weight, weld area.
Constraints: shear stress, bending stress, deflection, buckling, h 7 b.
Units: inches/lbs/psi. Defaults match standard beam benchmark.
