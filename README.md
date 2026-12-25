# Gravitational Nonlinear Hall Effect of Light in Kerr Scattering

Code, data, and Supplemental Material for the Letter by Shokhzod Jumaniyozov, Javlon Rayimbaev, and Chengxun Yuan.

## Contents

- `supplement.pdf`, `supplement.tex`: derivations, tables, and a guide to the scripts (`eqnums.tex`, `refs.bib`, and `tables/` are needed to compile it with REVTeX 4-2)
- `code/`: Python scripts
- `data/`: numerical output; exact Teukolsky eigenphases are in `data/phases/`
- `figures/`: figures of the Letter

## Use

    pip install -r requirements.txt
    cd code
    python3 light_minus_scalar.py      # light minus scalar wave, analytic
    python3 coefficient.py             # scalar eigenphases, second semiclassical order
    python3 scalar_symbol.py           # scalar and total coefficients
    python3 symbol_calculus.py         # double commutator
    python3 check_first_order.py       # first-order cancellation theorem
    python3 packet_test.py analyse     # tables from the stored data
    python3 make_figures.py            # figures from the stored data

To recompute the finite-packet data:

    python3 exact_phases.py 1.25 80 0  # one eigenphase grid: M*omega, b/M, a/M (minutes)
    python3 packet_test.py compute     # finite packets, about 5 min on 2 cores

## Main results

Units G = c = 1, reduced wavelength lb, impact parameter b, a > 0 for a corotating packet. Shifts of the exit direction relative to the ray bundle, positive away from the mass:

| shift of light | predicted | exact packets, extrapolated |
|---|---|---|
| static, in M^2 lb^2 / b^4 | 165 pi / 32 = 16.199 | 16.191 |
| rotation, in a M^2 lb^2 / b^5 | -30 pi = -94.25 | -94.23 |

All wave corrections to the exit direction vanish at first order in G.
