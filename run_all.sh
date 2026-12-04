#!/bin/sh
# Reproduces every number, table and figure of the revised manuscript.
# Run from this directory with the versions in requirements.txt.
# Runtime on two cores: about 4-5 hours, dominated by sim.py main.
set -e
mkdir -p results/raw
python3 c0_derivation.py                                   # Proposition 1(c): closed form of c0
python3 th_mono.py; python3 th_mono2.py                     # Propositions 1-2: monotonicity checks, ranges
python3 th_main.py avar if sigma remote boundary bias sign plug   # asymptotic variances, IFs, functionals
python3 th_cfine.py                                         # Section 5: choice of c
python3 alpha0.py                                           # Theorem 2: alpha = 0
python3 sim.py main dist overlap random_count               # Section 7 (or run 'sim.py reverse' in parallel)
python3 mis.py; python3 cov.py; python3 plug_sim.py         # misspecification, coverage, plug-in
python3 shapes.py; python3 ais_rep.py                       # shape measures, AIS application
python3 analyze.py                                          # configuration-level summaries -> results/sim_summary.json, simulation_results.csv
python3 mk_tables.py
python3 mk_simtables.py t_main t_weak t_boundary t_paired t_app t_ovl t_mis t_cov t_plug t_ais t_shapes fig_eps fig_dist fig_ais fig_cov
python3 figs.py if bias sign c
# Second revision (v2.1)
python3 th_mono3.py                                         # Proposition 2(c),(d): closed-form derivative of the winsorized shape function
python3 mdpde_init.py                                       # Section 7.4: starting values of the MDPDE
python3 cov2.py                                             # Table S3: interval lengths and unbounded intervals
python3 mk_r2tables.py                                      # Tables 12 and S3
