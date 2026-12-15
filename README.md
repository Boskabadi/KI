# KI
KI: Knowledge Interchange between deep learning and process dynamics

Code, data and figures for the paper Knowledge Interchange Between Deep Learning and Process Dynamics in the Agentic AI Era: Physics-Informed Temporal Representation for Bioprocess Monitoring, Control, and Optimization.

Mohammadreza Boskabadi and co-authors, Technical University of Denmark.

The paper proposes one dimensionless number, Λ, that expresses the look-back window of a sequence model in units of a process time scale, and a procedure for choosing that time scale before any model is trained.

Λ = T_M / τ ,  T_M = L · Δt

L is the window length in samples, Δt the sampling interval, T_M the window in physical time and τ the reference process time. Λ* is the window reported after the sweep.

Repository layout
Path	Contents
mapping/	The three questions, the mapping table and the routes for estimating τ, as a checklist to apply to a new process
case1_ktb1_anomaly/	Early anomaly detection on the KTB1 plant-wide model of continuous lovastatin production
case2_mes_softsensor/	Acetic acid soft sensor for microbial electrosynthesis, including the controlled two-run comparison of Section 4
data/	Datasets, or pointers to them where they are published elsewhere
figures/	Figures as they appear in the paper
Case 1, early anomaly detection, KTB1

A step of 0.1 g/L in the lactose feed at 10 h of a 200 h run, detected from five signals of the reactor and the hydrocyclone. The fault is one standard deviation of the normal run-to-run variation, so only the transient that follows it separates faulty from normal runs.

Quantity	Value
Sampling interval Δt	1 h
Reference time τ	140 h, the fresh-feed space time of R-101
Window range swept	1 to 96 h, Λ from 0.007 to 0.69
Λ*	0.09, a window of 12 h

Λ* is the shortest window not distinguishable from the best over five random partitions, which is the rule the paper prescribes.

Script	Purpose
code/build.py	Reads the raw runs into arrays
code/timescales3.py	Dead times and time constants per signal, by two independent routes
code/lstm_jax.py	LSTM detector, window sweep, attribution
code/fig_lstm.py, code/fig_cascade*.py	Figures

Run order: build.py, timescales3.py, lstm_jax.py <windows> <seed> <tag>, then the figure scripts. Set the dataset path at the top of build.py and lstm_jax.py.

Case 2, acetic acid soft sensor, MES

A soft sensor for acetic acid during the acetogenic stage, built on the cumulative volume of base dosed by the pH loop. Six batches, hourly grid, nested leave-one-batch-out validation.

Quantity	Value
Sampling interval Δt	1 h, resampled from 5 min
Reference time τ	357 h, the median duration of the accumulation period
Window range swept	1 to 48 h, Λ from 0.0028 to 0.134
Λ*	0.067, a window of 24 h

This case also carries the controlled comparison behind Section 4 of the paper: the same data and the same validation run twice, once with the original specification and once with the mapping given as an explicit instruction.

Reporting convention

Metrics are computed against the interpolated hourly labels, which are the target the models are trained on and the only continuous reference between offline samples. An offline measurement fixes the concentration at its own instant and carries no information about the hours in between, which is the interval a soft sensor exists to cover.

Reproducing a result on a new process
Decide whether a sequence model is needed at all. If the state is measured, or stored in a cumulative input or in elapsed batch time, report a static model and a persistence baseline first.
Choose the inputs from the balance or the control structure, then use a correlation screen only to drop duplicates and to locate dead time.
Fix τ before training, and record the candidates you rejected and why.
Check Δt against the fastest relevant time scale, roughly Δt no larger than one fifth of it.
Sweep Λ with Δt held fixed, and report Λ*, the baselines and, where a decision depends on the estimate, the error in the time of that decision.

mapping/checklist.md holds this as a form to fill in.

Environment

Python 3.11 or later, with numpy, pandas, scipy, scikit-learn, matplotlib, openpyxl and jax with optax. See environment.yml.

Status
Item	State
Case 1, KTB1 anomaly detection	Code and results included
Case 2, MES acetic acid soft sensor	Folder prepared, files to be added by the co-author
Data	Provenance tables in data/README.md to be completed before release
Paper	In preparation
Citation

See CITATION.cff. Please cite the paper rather than this repository alone.

Licence

Code under the MIT licence (LICENSE). Data under CC BY 4.0 (data/LICENSE) unless a dataset states otherwise.
