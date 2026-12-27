# Gravitational Nonlinear Hall Effect of Light in Kerr Scattering

Code, data, and Supplemental Material for the Letter by Shokhzod Jumaniyozov, Javlon Rayimbaev, and Chengxun Yuan. Version 2.0.

## Contents

- `supplement.pdf`, `supplement.tex`: derivations, tables, and a guide to the scripts (`eqnums.tex`, `refs.bib`, and `tables/` are needed to compile it with REVTeX 4-2)
- `code/`: Python scripts and one C++ program
- `data/data_packet.csv`: shifts of all finite packets; `data/data_budget.csv`: effect of the numerical parameters
- `data/phases/`: exact Teukolsky eigenphases used for the packets; `data/phases_140bit/`: phases from the 140-bit solver, for comparison
- `figures/`, `tables/`: figures of the Letter and tables of the Supplemental Material

## Requirements

Python 3.10 or later, the packages in `requirements.txt`, and `g++` with `libquadmath` (part of GCC). The results were produced with Python 3.13, numpy 2.5.3, scipy 1.18.1, sympy 1.14.0, mpmath 1.3.0, gmpy2 2.3.2, matplotlib 3.11.2, and GCC 13.3.

    pip install -r requirements.txt
    cd code

## Figures and tables from the stored data

    python3 extrapolate.py             # limits, uncertainties, and tables (seconds)
    python3 make_figures.py            # Figs. 1-3

## Recompute the finite packets

    python3 exact_phases.py 1.25 80 0  # one eigenphase grid: M*omega, b/M, a/M (seconds to a minute)
    python3 packet_test.py compute 2   # all 464 packet runs on 2 cores (about 15 min)
    python3 packet_test.py budget      # effect of the numerical parameters

The full set of grids is omega*b = 50, 70, 100, 140, 200, 300 and b/M = 40, 60, 80, 120, 160, 240, 320, 640 with a/M = 0, 0.8, -0.8.

## Checks

    python3 check_first_order.py         # on-shell matrix element, random multipoles
    python3 check_first_order_packet.py  # first-order theorem with finite packets and a general lens
    python3 check_wigner.py              # sign and moments of the ray weights
    python3 check_fast_phases.py         # C++ solver against the 140-bit solver
    python3 light_minus_scalar.py        # light minus scalar wave, analytic
    python3 coefficient.py               # scalar eigenphases, second semiclassical order
    python3 scalar_symbol.py             # scalar and total coefficients
    python3 symbol_calculus.py           # double commutator

## Main results

Units G = c = 1, reduced wavelength lb, impact parameter b, a > 0 for a corotating packet. Shifts of the exit direction relative to the ray bundle, positive away from the mass. The uncertainty of the last digit is numerical and does not use the prediction.

| shift | predicted | exact packets, extrapolated |
|---|---|---|
| scalar wave, static, in M^2 lb^2 / b^4 | 39 pi / 32 = 3.8288 | 3.8290(5) |
| light, static, band-position bundle | 75 pi / 32 = 7.3631 | 7.3633(6) |
| light, static, energy-density bundle | 165 pi / 32 = 16.1988 | 16.1990(9) |
| scalar wave, rotation, in a M^2 lb^2 / b^5 | -12 pi = -37.699 | -37.71(3) |
| light, rotation, band-position bundle | -15 pi = -47.124 | -47.13(3) |
| light, rotation, energy-density bundle | -30 pi = -94.248 | -94.27(4) |

For a packet that passes outside a stationary vacuum lens, the wave corrections to the exit direction vanish at first order in G, at every algebraic order in the wavelength.

## Changes since version 1.0

- Eigenphases on a denser grid, interpolated in 1/l. The old interpolation limited the rotational shifts at b = 40M to about 0.1 to 1 percent.
- The bundle weights use the exact Wigner function; the sign of the Berry shift, which enters only the out-of-plane control, is corrected.
- Six frequencies and eight impact parameters, common fit, and an uncertainty for each limit.
- Second reference bundle, matched to the photon position in the band.
