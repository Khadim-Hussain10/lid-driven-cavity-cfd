# Lid-Driven Cavity Flow Solver with a Machine Learning Surrogate

In this project I wrote a finite difference solver for 2D lid-driven cavity flow in Python, checked it against the benchmark data of Ghia, Ghia and Shin (1982), and then used it to generate a small dataset for surrogate models that predict flow features from the Reynolds number.

Everything is in one notebook, [`lid_driven_cavity_cfd.ipynb`](lid_driven_cavity_cfd.ipynb), which contains the explanations, code, figures and saved outputs.

## The problem

A unit square cavity is filled with an incompressible fluid. The top wall (the lid) moves to the right with speed $U = 1$ and the other three walls are fixed. The moving lid drives one large primary vortex and, depending on the Reynolds number, smaller secondary vortices in the corners. Because the geometry is simple and accurate reference solutions exist, this is a standard test problem for incompressible flow solvers.

## Mathematical formulation

I used the streamfunction–vorticity form of the 2D incompressible Navier–Stokes equations. With streamfunction $\psi$ and vorticity $\omega$,

```math
u = \frac{\partial \psi}{\partial y}, \qquad v = -\frac{\partial \psi}{\partial x}, \qquad \nabla^2 \psi = -\omega,
```

and the vorticity transport equation is

```math
\frac{\partial \omega}{\partial t} + u\frac{\partial \omega}{\partial x} + v\frac{\partial \omega}{\partial y} = \frac{1}{Re}\nabla^2 \omega .
```

On all walls $\psi = 0$. The wall vorticity is not known in advance, so it is computed at every step from Thom's formula, where $\psi_{\text{adj}}$ is the streamfunction at the first interior node next to the wall:

```math
\omega_{\text{wall}} = -\frac{2\,\psi_{\text{adj}}}{h^2} \quad \text{(fixed walls)}, \qquad
\omega_{\text{lid}} = -\frac{2\,\psi_{\text{adj}}}{h^2} - \frac{2U}{h} \quad \text{(moving lid)}.
```

## Numerical method

- **Grid.** The grid is uniform, with $N \times N$ points and spacing $h = 1/(N-1)$.
- **Space.** Second-order central differences are used for the convection and diffusion terms.
- **Time.** Explicit Euler time stepping with $\Delta t = \min(0.25 h^2 Re, 0.5 h/U)$, using the stopping criterion below.
- **Each time step:**
  1. Update the interior vorticity.
  2. Solve the Poisson equation for $\psi$.
  3. Apply Thom's formula on the walls.
  4. Recompute $u$ and $v$ from $\psi$.
- **Poisson solver.**
  - At Re = 100 on the 41 × 41 grid I used Jacobi iteration. Before using it, I checked it on a manufactured solution, $\psi = \sin(\pi x)\sin(\pi y)$, where the maximum error was $1.9 \times 10^{-4}$.
  - For the finer grids I assembled the five-point Laplacian as a sparse matrix, factorized it once with SciPy's `splu`, and reused the factorization at every time step.
- **Steady state.** The convergence criterion is met when the largest change in $\omega$ between two consecutive time steps falls below a tolerance: $10^{-4}$ for the first Re = 100 run, and $10^{-6}$ for all runs with the sparse solver. The dataset loop saves the extracted features without explicitly checking the returned convergence measure.

## Validation against Ghia et al. (1982)

I compared the $u$ velocity along the vertical centreline ($x = 0.5$) and the $v$ velocity along the horizontal centreline ($y = 0.5$) with the tabulated benchmark values. My solution was interpolated to the benchmark points.

| Re | Grid | Poisson solver | Time steps | Max error in $u$ (RMS) | Max error in $v$ (RMS) |
|---|---|---|---:|---:|---:|
| 100 | 41 × 41 | Jacobi | 792 | 0.0065 (0.0032) | 0.0047 (0.0028) |
| 400 | 129 × 129 | Sparse LU | 10,297 | 0.0054 (0.0026) | 0.0030 (0.0020) |
| 1000 | 129 × 129 | Sparse LU | 18,574 | 0.0137 (0.0082) | 0.0080 (0.0054) |

The primary vortex moves towards the centre of the cavity as Re increases: $\psi_{\min} = -0.1013$ at (0.625, 0.750) for Re = 100, $-0.1128$ at (0.555, 0.609) for Re = 400 and $-0.1154$ at (0.531, 0.570) for Re = 1000. These locations are grid nodes, so their precision is limited by the grid spacing.

I typed the benchmark values from the tables in the paper. For Re = 400, three of the $v$ points are left out of the comparison because I could not confirm their values.

## Simulation dataset

I ran the solver for 37 Reynolds numbers, $Re = 100, 125, \dots, 1000$, on an **81 × 81 grid** and saved six features from each run in [`cavity_dataset.csv`](cavity_dataset.csv):

| Feature | Meaning |
|---|---|
| `psi_min` | Minimum streamfunction (strength of the primary vortex) |
| `x_c`, `y_c` | Position of the primary vortex centre (grid node of $\psi_{\min}$) |
| `u_min` | Minimum $u$ on the vertical centreline |
| `v_max`, `v_min` | Maximum and minimum $v$ on the horizontal centreline |

The 81 × 81 dataset grid is coarser than the 129 × 129 grid used for the Re = 400 and Re = 1000 benchmark checks. I would expect the coarser grid to resolve sharp gradients less accurately, especially near Re = 1000. I did not measure the 81 × 81 grid error separately against Ghia et al.

## Surrogate models

Each feature was modelled as a function of Re alone, with two models:

- **Cubic polynomial:** `numpy.polyfit` of degree 3 in $Re/1000$.
- **Random Forest:** `RandomForestRegressor` with 200 trees.

The 37 samples were split once into 27 training and 10 test points (`train_test_split`, `test_size=0.25`, `random_state=42`). Test-set results:

| Feature | Polynomial RMSE | Polynomial $R^2$ | Random Forest RMSE | Random Forest $R^2$ |
|---|---:|---:|---:|---:|
| `psi_min` | 0.0002 | 0.9766 | 0.0002 | 0.9750 |
| `x_c` | 0.0026 | 0.9854 | 0.0046 | 0.9544 |
| `y_c` | 0.0060 | 0.9671 | 0.0059 | 0.9679 |
| `u_min` | 0.0016 | 0.9971 | 0.0030 | 0.9904 |
| `v_max` | 0.0008 | 0.9996 | 0.0033 | 0.9925 |
| `v_min` | 0.0042 | 0.9908 | 0.0052 | 0.9859 |

The cubic fit had the higher $R^2$ for five of the six features, and the Random Forest was slightly better for `y_c`. The weakest results were for the vortex centre coordinates: `y_c` for the polynomial and `x_c` for the Random Forest. This is expected, because the vortex centre is taken from the nearest grid node and therefore changes in steps of $h = 0.0125$ rather than smoothly.

These scores come from a single split with only 10 test points. They show that the models interpolate the dataset well within Re = 100 to 1000, but they are not a general estimate of predictive accuracy. They also measure how well the surrogate reproduces the 81 × 81 simulations, not how close either one is to the exact flow.

## Computational cost

At Re = 550, one complete simulation on the 81 × 81 grid took about **14.74 s**. A single evaluation of the cubic polynomial for one feature, `v_max`, took about **0.1376 ms**. Both were measured once with `time.time()`.

I timed only the `v_max` polynomial evaluation. The notebook contains no combined timing for the six features and no Random Forest timing. A single short call also gives an imprecise estimate of evaluation time, so these measurements cannot establish a speedup for the complete surrogate.

## Limitations

- The dataset uses an 81 × 81 grid, which is coarse at the upper end of the Re range, and no grid refinement study was carried out on it.
- Steady state is judged by the change in vorticity between two time steps. This depends on $\Delta t$ and is not the same as checking the residual of the steady equations.
- The vortex centre is located at the nearest grid node, so `x_c` and `y_c` are quantized.
- The surrogate models use 37 samples and a single input (Re). They should not be used outside Re = 100 to 1000, where they would be extrapolating.
- Model performance is based on one random train/test split.
- The timing comparison uses single measurements of one simulation and one single-feature polynomial evaluation.
- The benchmark values were typed by hand, and three Re = 400 points were excluded.

## How to run

Open `lid_driven_cavity_cfd.ipynb` in Google Colab or Jupyter and run all cells from top to bottom. The notebook uses NumPy, SciPy, Matplotlib, pandas and scikit-learn. Library versions are not recorded in the notebook, and there is no requirements file.

Regenerating the dataset reruns all 37 simulations, which takes several minutes. The saved `cavity_dataset.csv` can be used directly for the machine learning section.

## Repository structure

```text
├── lid_driven_cavity_cfd.ipynb   # solver, validation, dataset generation and surrogate models
├── cavity_dataset.csv            # 37 simulations, Re = 100 to 1000 (81 × 81 grid)
└── README.md
```

## Future directions

- Grid refinement and a stricter steady-state check for the dataset simulations.
- Comparing the surrogates with classical interpolation (for example linear or spline interpolation in Re) on the same data.
- Cross-validation in place of a single split, and timing of the complete surrogate.

## Reference

Ghia, U., Ghia, K. N., and Shin, C. T. (1982). High-Re solutions for incompressible flow using the Navier–Stokes equations and a multigrid method. *Journal of Computational Physics*, 48, 387–411. [DOI](https://doi.org/10.1016/0021-9991%2882%2990058-4)

## Author

Khadim Hussain, MS Data Science student, Quaid-i-Azam University, Islamabad

- BS in Mathematics, International Islamic University Islamabad
- Email: khadimnetworks@gmail.com
- GitHub: https://github.com/Khadim-Hussain10
