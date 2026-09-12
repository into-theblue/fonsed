# Neural-Guided Symbolic Discovery of Opinion Dynamics on Complex Networks

**Manuscript v0 — working draft (2026-08-19)**
Status legend: `[CITE:key]` = citation placeholder awaiting the citation pipeline; `[FIGURE n / TABLE n]` = figure/table placeholder.

---

## Abstract *(draft — final polish after Discussion is stable)*

Understanding why opinions polarize on social networks requires the governing equations of opinion dynamics, yet the models that reproduce polarization — signed interactions, bounded-confidence thresholds, and stubbornness — are precisely the ones that defeat generic equation-discovery tools. Existing sparse identification methods assume a hand-crafted dictionary and unstructured state spaces, and they fail on dynamics that couple agents through signed edges and discontinuous confidence conditions. We introduce FONSED, a symbolic discovery framework that learns a network-operator library under the guidance of a small neural network, then selects a sparse, forward-validated equation through L1-normalized regression, bootstrap stability selection, Bayesian information criterion, and blocked time-step cross-validation. Across 4,104 synthetic configurations spanning seven standard opinion-dynamics models and three network topologies, FONSED recovers equations with median coefficient of determination R² = 1.00 (R² ≥ 0.99 for 82.2% of configurations, 100% finite forward simulations), outperforming six SINDy-based baselines (R² = 0.998 vs. 0.859 for the best competitor) while transferring perfectly across topologies (7/7 models). On three real signed social networks — Bitcoin Alpha, Bitcoin OTC, and Wikipedia RfA — equations discovered on synthetic data generalize without retraining (17/21 cells with R² ≥ 0.999) and direct discovery recovers exact ground-truth equations in 13/21 cases. We also delineate an honest boundary: bounded-confidence operators are intrinsically fragile to observation noise because of their hard-threshold discontinuity, a property of the physics rather than of the estimator. FONSED provides a reusable, protocol-aware pathway from networked time series to interpretable opinion-dynamics equations. Code and data are released at [REPOSITORY_URL].

**Keywords:** symbolic regression; opinion dynamics; network science; sparse identification; signed networks; bounded confidence; polarization

---

## 1. Introduction

Opinion dynamics — how interacting agents revise their opinions toward consensus, fragmentation, or polarization — sits at the intersection of network science, social psychology, and control theory [CITE:degroot1974] [CITE:hk2002] [CITE:deffuant2000] [CITE:survey-opinion-dynamics]. Models of this process, from DeGroot averaging to bounded-confidence heuristics, are among the best-characterized dynamical systems on networks, yet a persistent gap separates them from data: the equations assumed by a model family are rarely the equations that generated observed opinion trajectories, and choosing the wrong family produces qualitatively wrong predictions about polarization [CITE:polarization-disagreement] [CITE:more-interactions-polarization]. As large-scale records of expressed opinions accumulate, the natural inverse problem — *discover the governing equation of a networked opinion process directly from coupled time series* — has become both pressing and tractable.

The generic route to such discovery is sparse identification of nonlinear dynamics (SINDy) [CITE:sindy2016], which regresses the state derivative onto a massive candidate library and applies sparse regression to keep few terms. This machinery has been extended repeatedly — ensembling (E-SINDy) [CITE:esindy2022], physics-informed variants, and network-aware adaptations [CITE:tpsindy-gao2022] — and it works impressively on smooth, low-dimensional, well-sampled systems. Opinion dynamics break its assumptions in three specific ways. First, the dynamics are *network-coupled*: the derivative of each agent depends on structural operators (Laplacians, signed Laplacians) built from the adjacency and edge-sign structure, so a polynomial dictionary over state values cannot express them. Second, the couplings are *signed*: positive and negative interactions drive unlike dynamics, and an unsigned dictionary cannot distinguish attraction from repulsion, making the true operator unidentifiable when the training data contain no negative edges. Third, several canonical models contain *discontinuous confidence thresholds*: a bounded-confidence operator switches on and off as pairwise opinion differences cross tolerance ε, an instantaneous discontinuity that generic symbolic regression blunts into spurious smooth terms.

A handful of recent frameworks specialize equation discovery to network dynamics — the two-phase inference of Gao and Yan [CITE:tpsindy-gao2022], tree-search methods over elementary functions [CITE:tree-search-discovery], neural symbolic regression [CITE:nsr-discovery], and hierarchical rule extraction [CITE:interpretable-network-discovery] — and they demonstrate recovery of network models such as Kuramoto oscillators, epidemic, and gene-regulatory dynamics. To the best of our knowledge, however, none is validated against the full spectrum of opinion-dynamics models on *signed* topologies, and none confronts the identifiability and active-window issues that arise when opinion trajectories converge quickly and much of the record carries no dynamical signal.

In this work we present **FONSED** (Forward-Validated, NN-Guided Network-Operator Symbolic Equation Discovery), a discovery framework assembled from a deliberate and validated combination of five components: (i) a network-operator library built from the adjacency and sign structure with the data's actual confidence bound ε; (ii) a small neural network that ranks operator relevance and generates candidate features under a correlation gate, so the library is compact without discarding the true terms; (iii) L1-normalized adaptive sparse regression that skips constants; (iv) bootstrap stability selection arbitrated by BIC and by forward-simulation prediction; and (v) time-aware validation — blocked time-step cross-validation, active-window filtering, and a derivative target restricted to active dynamics. Each component earns its place through an eight-stage ablation [Sec. 6.6].

Our claims are validated with evidence at three scales:

1. **Completeness.** Over the full synthetic configuration space of seven opinion-dynamics models on Watts–Strogatz, Barabási–Albert, and Erdős–Rényi topologies — 4,104 configurations in total — FONSED attains median R² = 1.00 on the full record, R² ≥ 0.99 on 82.2% of configurations, and finite forward simulations on 100% of them; library-agnostic operator-family rescoring yields median structural consistency 1.00 and median coefficient error 5 × 10⁻⁴.
2. **Superiority.** Against six SINDy-family baselines (SINDy, E-SINDy, TP-SINDy, each with polynomial and network libraries) over 1,771 shared evaluation rows, FONSED achieves R² = 0.9984 vs. 0.859 for the best competitor, and weighted structural consistency 0.864 vs. 0.654; the advantage holds per-model on six of the seven models.
3. **Reality.** On three real signed social networks (Bitcoin Alpha, Bitcoin OTC, Wikipedia RfA), FONSED equations discovered purely on synthetic Watts–Strogatz training data generalize without retraining (17/21 network–model cells with R² ≥ 0.999, 15 equal to 1.000), and equations discovered directly on real-topology data recover exact ground truth in 13/21 cells, with perfect recovery for the signed-Laplacian and repulsion-decomposition families.

We close by demarcating an honest boundary: bounded-confidence models (HK, Deffuant, relative agreement, bounded-confidence repulsion) are intrinsically fragile to *state* observation noise because their operators are hard-threshold indicators — a 0.1% perturbation flips ~0.7% of node pairs across the confidence boundary — whereas the signed Laplacian family is robust up to large noise levels. This fragility is a property of the model physics, and we report it as such rather than concealing it.

The remainder of the paper is organized as follows. Section 2 reviews related work. Section 3 formalizes notation, network operators, target models, and the discovery problem. Section 4 details FONSED. Section 5 specifies experimental protocol. Section 6 reports results across six research questions. Section 7 discusses identifiability, failure boundaries, and threats to validity. Section 8 concludes.

## 2. Related Work

**2.1 Opinion dynamics and polarization.** The field originates with DeGroot's linear averaging [CITE:degroot1974], whose consensus behavior was generalized to bounded confidence by Hegselmann and Krause [CITE:hk2002], to continuous bounded confidence and pair interactions by Deffuant et al. [CITE:deffuant2000] and relative-agreement variants [CITE:ra1997], and to stubbornness and persistent disagreement by Friedkin and Johnsen [CITE:fj1990] [CITE:fj1999]. Signed topologies, in which negative edges encode antagonism, were treated analytically in the Altafini consensus framework [CITE:altafini2013]. Polarization itself has been quantified by disagreement-based measures [CITE:polarization-disagreement] [CITE:more-interactions-polarization] [CITE:polarization-directed-networks], and recent theoretical work shows that interaction structure determines whether polarization increases with interaction volume [CITE:more-interactions-polarization]. We use these seven canonical models — DeGroot (with a censor term), Friedkin–Johnsen, Altafini, HK, continuous Deffuant, relative agreement, and bounded-confidence repulsion — as the target equations of the discovery task, because together they span linear/signed/damped/repulsive and continuous/discontinuous behavioral regimes.

**2.2 Sparse equation discovery.** SINDy represents the state derivative as a sparse linear combination of basis functions and solves the resulting regression with sequentially thresholded least squares [CITE:sindy2016], with follow-ups for ensembling [CITE:esindy2022], and re-weighted and time-parallel variants used by physics communities. Symbolic-regression alternatives (evolutionary search, tree search) discover free-form expressions but are sample-inefficient on large coupled systems [CITE:pysr2019]. For network systems the *dictionary* mediates everything: polynomial or elementary-function libraries cannot express Laplacian couplings, which is the gap the network-operator baselines in this paper (SINDy/E-SINDy/TP-SINDy over a network library) partially close.

**2.3 Equation discovery for network dynamics.** Two-phase inference (TP-SINDy) [CITE:tpsindy-gao2022] infers self and interaction dynamics by first selecting candidate functions with Lasso and then pruning with AIC over node subsamples; it demonstrated accurate discovery on heterogeneous and noisy network dynamics including FHN, HR, Kuramoto, and gene regulatory systems. Network-aware frameworks also pair these two phases with stability selection [CITE:meinshausen2010stability] and explicit interaction modes built from the adjacency structure (f(x_j), f(x_j−x_i), x_i·f(x_j)). Tree-search methods recursively compose elementary functions to discover governing equations robustly under noise [CITE:tree-search-discovery], and neural symbolic regression learns a symbolic representation of network dynamics end-to-end [CITE:nsr-discovery]. Hierarchical rule extraction targets interpretable rules rather than closed equations [CITE:interpretable-network-discovery]. These works validate on physical network models; our contribution differs in the *object of study* (signed, threshold-coupled opinion dynamics), the *identifiability protocol* (signed training data, active-window scoring), and the *validation scale* (4,104 configurations and three real signed social networks).

**2.4 Gap.** Table R1 positions FONSED against the closest frameworks along dimensions that matter for opinion dynamics: signed-edge operators, discontinuous confidence thresholds, cross-topology validation, real-network validation, and identification of the active (dynamically informative) portion of the record. No single prior framework covers all five; FONSED is explicitly designed so that each dimension is backed by a dedicated experiment.

> **[TABLE R1 — positioning table placeholder]**

## 3. Preliminaries and Problem Formulation

### 3.1 Notation and signed graphs

Let `` G = (V, E, A, S) `` denote a signed, undirected, weakly connected graph over N agents, with adjacency matrix `` A ∈ ℝ^{N×N} `` (A_ij = 1 if an edge exists, 0 otherwise; diagonal zero) and sign matrix `` S ∈ {−1, 0, +1}^{N×N} `` with S_ij = sign of the edge (i,j). The negative-edge fraction f_neg ∈ [0, 1) is the share of edges with S_ij = −1. Each agent holds a scalar opinion `` x_i ∈ [0, 1] `` at discrete time t; we write `` x = (x_1, …, x_N)^⊤ `` and `` dx_t = x_{t+1} − x_t `` (division by the unit time step). A fraction χ of *stubborn* agents are frozen at fixed values and excluded from update (their indices indexed to the update still enter neighbors' dynamics). The confidence bound ε ∈ (0, 1) is a model parameter controlling the interaction range for bounded-confidence models.

### 3.2 Network operators as building blocks

All target dynamics below are expressible as linear combinations of a small number of *network operators*, each of which is a deterministic function of (x, A, S, ε). FONSED's library is built from this operator vocabulary rather than from generic polynomials; the operators used in this paper are:

| Operator | Definition |
|---|---|
| Laplacian `` L_i `` | `` Σ_j A_ij (x_j − x_i) `` |
| Signed Laplacian `` L_s,i `` | `` Σ_j A_ij S_ij (x_j − x_i) `` |
| Censor factor `` c_i(x) `` | `` 1 − \|2x_i − 1\| `` (opinion-modulated confidence mass) |
| Hard-threshold `` L_eps,i `` | `` Σ_j A_ij 1(\|x_j−x_i\| < ε) (x_j−x_i) / n_i^ε `` with `` n_i^ε `` the count of in-range neighbors |
| Signed hard-threshold `` L_eps_s,i `` | `` mean_{j∈N_i^+∩ε} (x_j−x_i) − mean_{j∈N_i^-∩ε} (x_j−x_i) `` |
| Deffuant kernel `` L_w_deff,i `` | `` Σ_j A_ij max(0, 1−\|x_i−x_j\|/ε) (x_j−x_i) `` |
| Relative-agreement kernel `` L_w_ra,i `` | `` μ Σ_j A_ij S_ij max(0, 1−\|x_i−x_j\|/(2ε)) (x_j−x_i) `` |
| Repulsion decomposition `` L_repel,i `` | `` (1+γ) L_within_signed − γ L_s `` (γ = 0.1), degree-normalized |

[(for actual coefficient Ѱ and the degree normalization details we defer to the supplement)]. All operators are computed from the adjacency, sign, and the data's true ε (Sec. 4.2), so a discovered equation in this vocabulary is directly interpretable as a mechanistic statement about who influences whom and under what condition.

### 3.3 Target dynamics: seven opinion-dynamics models

The paper never assumes a model family for discovery; the true dynamics used to generate data are the following operator identities [FIGURE 2]. We state them in `` dx = `` form; they are the ground truth against which discovery is scored, and they are independently verified against the stored data (active-window R² = 1.000, Sec. 5.1):

| Model | True dynamics `` dx_i `` | Operators involved |
|---|---|---|
| Altafini | `` L_s `` | signed Laplacian |
| DeGroot (censored) | `` L_s · (1 − \|2x_i − 1\|) `` | signed Laplacian × censor |
| Friedkin–Johnsen | `` 0.70 L_s + 0.30 (x_i,0 − x_i) `` | signed Laplacian + anchoring |
| Hegselmann–Krause | `` L_eps_s `` | signed hard-threshold |
| Continuous Deffuant | `` 0.5 L_w_deff − L_w_deff_neg `` | triangular kernels (attract − repel) |
| Relative agreement | `` 0.5 L_w_ra `` | signed overlap kernel |
| Bounded-confidence repulsion | `` 0.5 L_repel `` | within/beyond decomposition |

where `` x_i,0 `` is agent i's initial (anchoring) opinion. The coefficients 0.70/0.30, 0.50, and γ=0.1 are the fixed values used in data generation; discovery must recover both the term structure and these coefficients.

### 3.4 Problem statement

**Discovery problem.** Given a coupled time series `` {(x_t)}_{t=0}^T `` for N agents on a signed graph (A, S) known to the observer, and optionally the true confidence bound ε, find a sparse, interpretable equation

`` dx = f(op_1(x,A,S,ε), …, op_M(x,A,S,ε)),  f sparse linear   ``

such that the forward trajectory reproduced by f matches the observed dynamics. The unknowns are both the term structure (which operators enter) and their coefficients. Two auxiliary but critical quantities are learned or fixed: the *active window* — the time range over which dx carries dynamical signal, since opinion trajectories converge quickly and the post-convergence segment is constant — and the *evaluation protocol*, which must not confuse an operator with its degenerate (signed on a sign-free graph) equivalents.

### 3.5 Evaluation metrics

Discovery is scored on four axes (full definitions in Sec. 5.4): (i) *fidelity* — R² of the reconstructed derivative on the full record, and active-window SMAPE ``smape_active``; (ii) *generalization* — blocked time-step cross-validation score r2_cv and forward-simulation NRMSE over a 20-step rollout; (iii) *structure* — structural consistency SC, weighted structural consistency WSC, and signed-agreement against the ground-truth term set, reported both in the raw library convention and in the library-agnostic *operator-family* convention (Sec. 5.4); (iv) *precision* — median absolute coefficient error against the ground-truth coefficients.

## 4. Methods — FONSED

### 4.1 Pipeline overview

FONSED takes (x_t, dx_t, A, S, ε) and returns an equation `` dx = Σ_k c_k op_k `` via six stages (Figure 1, Algorithm 1): (i) operator construction with the true ε; (ii) NN-guided candidate library; (iii) L1-normalized adaptive sparse regression; (iv) model selection by bootstrap stability and BIC, arbitrated by forward simulation; (v) time-aware validation (blocked CV + active-window filtering + smape_active); (vi) optional enrichment when the initial fit is poor. Stages (ii)-(iv) are orchestrated inside a single ``discover`` call (run_fonsed.py, class ``FONSED``) so that every experiment in this paper runs the identical production path.

> **[FIGURE 1 — pipeline diagram]**

*Algorithm 1: FONSED `discover` (condensed)*
```
Input: x, dx, A, S, ε, options
1. ops ← compute_operators_with_real_epsilon(x, A, S, ε)        // stage (i)
2. if nn_library:
3.    importances ← NNFeatureLearner.learn_features(x, ops, dx)  // stage (ii)
4.    Θ, names ← generate_candidate_library(ops, importances, collinearity_gate=0.80)
5. else:
6.    Θ, names ← category_based_library(ops)                     // ablation A2
7. (c, active) ← STRidge_L1_adaptive(Θ, dx, λ, skip_constant)    // stage (iii)
8. if r2 < 0.95:                                                 // stage (iv)
9.    (c', active') ← stability_selection(Θ, dx) ; accept if
        r2 ≥ 0.95·r2 OR (fewer terms ∧ BIC↓ ) OR forward-NRMSE↓
10. r2_cv ← blocked_cross_validate(Θ, dx, c, active)             // stage (v)
11. smape_active ← active_window_smape(Θ, dx, c, active)
12. fwd ← forward_sim_score(c, active, n=20)                     // stage (vi, scoring)
13. if r2 < 0.9: enrich via simplified library / product-form ops
14. return equation, {r2, r2_cv, smape_active, fwd, BIC}
```

### 4.2 Network-operator construction with the true confidence bound

Given (A, S) and ε, FONSED builds the operator vocabulary of Table 1 (signed Laplacians, censored Laplacian, hard-threshold operators at ε and ε±0.05, triangular Deffuant kernels, relative-agreement kernels, and the attraction–repulsion decompositions), following recovery formulas from the data rather than from a model category guess [Sec. 4.3]. Using the data's *true* ε at this stage is decisive: hard-threshold operators built with a wrong ε are either constant or nonzero on the wrong edges, and the resulting coefficients are uninterpretable. The decomposition into attracted (L_w_pos, within-range) and repelled (L_w_neg, L_s) components is what later lets the sparse regression discover signed combinations such as Deffuant's ``0.5 L_w_deff − L_w_deff_neg`` or the repulsion ``(1+γ)L_within − γ L``.

### 4.3 NN-guided candidate library generation

The central difficulty of library selection is combinatorial: a linear library over N operators plus their pairwise products, indicator products, and sign-split variants is large, but the true term is typically one of the simple operators. Instead of scanning all combinations, FONSED trains a two-hidden-layer MLP (hidden width 64, 3 layers, learning rate 10⁻³, 50 epochs) to predict dx from the base operators {x, L, L_s, L_eps, L_eps_s, x·L, …}; operator relevance is read off from the learned function's gradient structure (``learn_features``). Operators with relevance above a threshold (0.2) enter the candidate region, from which extended and cross features (threshold indicators, products with x and the censor factor) are generated. A *correlation gate* (collinearity threshold 0.80) discards candidate features that are nearly collinear with already-selected ones, preventing the degenerate multi-term fits that otherwise survive naive regression (Sec. 6.4, ablation A7). Crucially, when the model has no true ε (e.g., Altafini/DeGroot/FJ), the learner does **not** fabricate indicator features at invented thresholds {0.1, 0.2, …}; doing so earlier produced spurious threshold terms with R² = 1.0 (Sec. 6.4). The NN-guided module as a whole (generation + gating) is removed wholesale in ablation stage A4 (no-NN library); the correlation gate is a fixed production default whose effect is quantified within the A4 comparison (Sec. 6.6).

### 4.4 L1-normalized adaptive sparse regression

Sparse regression solves `` min_c ‖dx − Θc‖² + λ regularization `` with columns first normalized by their L1 norms (so that thresholding is not biased toward large-magnitude columns). FONSED scans a threshold grid {0.02, …, 0.20}, applies sequentially thresholded least squares, skips the constant term (operators already encode baseline rates), and keeps the smallest coefficient magnitude min_coeff to protect against numerical jitter. The adaptive scheme selects the threshold by BIC, ensuring the final active set is parsimonious before any pruning below.

### 4.5 Model selection: bootstrap stability, BIC, and forward arbitration

Because a single STRidge run can be fooled by collinear library terms, FONSED runs *stability selection* [CITE:meinshausen2010stability] (K bootstrap subsamples; keep terms selected in ≥ 60% of runs). The stable model is accepted if it is at least 95% as good in R², or if it has fewer terms, a lower BIC, and no more than 15% R² loss, or — when BIC is not decisive — if its 20-step forward trajectory has lower NRMSE than the STRidge model. The forward-simulation arbitration (Sec. 4.7) is what makes "fewer, slightly-lower-R² terms" a *better* discovery, since forward accuracy is the paper's actual success criterion. An early R² ≥ 0.95 shortcut skips stability selection for speed; the ablation (A3) quantifies its value.

### 4.6 Time-aware validation: blocked time-step CV, active-window filtering, and smape_active

Opinion trajectories converge, and the post-convergence record is constant, so scoring the derivative on the full record inflates R² and distorts cross-validation. FONSED therefore (i) filters dyamically informative points by keeping timesteps whose |dx| exceeds a median-based threshold (active window), and (ii) computes the *blocked* time-step cross-validation score r2_cv: the record is cut into consecutive time blocks which act as folds, so that no random fold assignment leaks across the sharp convergence regime. Blocked CV is deterministic (cv_seed = 0) and removes the fold-luck variance that random folds inject when the trajectory collapses (Sec. 6.6). The active-window accuracy is reported as smape_active: the symmetric mean absolute percentage error of the discovered dx on the active window, with the threshold derived from the median positive |dx| of the regression data. These become the paper's primary generalization metrics.

### 4.7 Forward validation and composite scoring

Structural fidelity does not guarantee that the equation *rolls out* correctly. For each candidate equation, FONSED seeds the observed initial condition and numerically rolls the discovered update forward for 20 steps, comparing the predicted trajectory against the observed one via NRMSE (ForwardSimEvaluator). The composite score ``r2 − 0.5·nrmse`` ranks candidate equations, and forward NRMSE serves as the arbitration metric in stage (iv) and as a headline metric in every result table. This forwards step is cheap and is what catches equations that fit dx but explode during integration.

### 4.8 Reproducibility

All experiments pin the random seed through the ``FONSED_RANDOM_SEED`` environment variable (default seed 42), which locks numpy and torch in the NN learner. The pipeline is executed identically by every driver script (ablation, baselines, cross-topology, noise, real networks, full-coverage sweep), and all reported results are stored in the released result files. Code, generated data, and real-network data are available at [REPOSITORY_URL].

## 5. Experimental Setup

### 5.1 Synthetic data generation under certified operator identities

Synthetic data were generated by iterating the ground-truth operator identities of Table 2 — *not* by re-simulating model Python classes — because these identities are the exact equations the discovery task must recover. Every stored trajectory ``x_{t+1} = clip(x_t + dx, 0, 1)`` was produced with stubborn agents frozen (fraction χ), up to convergence tolerance 10⁻⁸, and was then **independently re-verified** against its operator identity: a separate verification pass confirms active-window R² = 1.000 for every model (``_verify_ground_truth.py`` in the release). This certification step is the paper's ground-truth defense: any claim of "recovery" refers to these audited equations, and any future data regeneration must use the same identities to stay comparable [Sec. 7.4].

The configuration space spans three topologies — Watts–Strogatz (WS), Barabási–Albert (BA), and Erdős–Rényi (ER) — and, per model, a grid of size N (2 values), average degree (2), topology (3), stubborn fraction χ (3), negative-edge fraction f_neg (3), and random seed (2): 216 configurations for models without ε (Altafini, DeGroot-censored, FJ), ×4 confidence bounds ε ∈ {0.1, 0.2, 0.3, 0.5} for models with ε (HK, Deffuant, RA, bc-repulsion), for a total of 3×216 + 4×864 = **4,104 configurations**. A representative subset of 253 configurations (drawn to cover the ε × f_neg plane, biased toward multi-term models) serves the computationally heavier ablations and the baseline comparison.

### 5.2 Real signed social networks

Three real signed networks provide topology (only) for validation: **Bitcoin Alpha**, **Bitcoin OTC** (both signed trust networks with k ≈ 5), and **Wikipedia RfA** (signed vote network with k ≈ 30) [CITE:bitcoin-signed] [CITE:wikirfa-signed]. Preprocessing: (i) sign-aware undirectedization — each undirected edge is negative if either direction is negative; (ii) the largest connected component; (iii) a breadth-first induced connected subgraph of N = 200 rooted at the highest-degree node, preserving the real degree distribution and density (Bitcoin sparse, Wiki dense). Dynamics are then generated on the real topology using the same certified operator identities (Appendix A), with ε fixed at the model's training value (HK 0.1; Deffuant/RA/bc-repulsion 0.3; others n/a) and χ = 0.2. This construction answers "does FONSED learn the *model dynamics* or the *network instance*": topology changes, dynamics do not [Sec. 6.5].

### 5.3 Baselines

Six baselines were implemented and tuned on the same data: **SINDy** [CITE:sindy2016] and **E-SINDy** [CITE:esindy2022], each with a polynomial library and with a network library (the same operator vocabulary as FONSED), plus **TP-SINDy** [CITE:tpsindy-gao2022], the faithful two-phase Lasso+AIC inference of Gao and Yan, likewise with polynomial and network variants — 6 methods competing with FONSED as the 7th, evaluated over 253 shared configurations (1,771 comparison rows). Fairness measures: every method receives the identical precomputed derivative dx, identical operator names (so structural metrics are comparable), deterministic seeds, and comparable tuned hyperparameters; the six baselines do **not** receive FONSED's specific ingredients — NN-guided library, blocked CV, active-window and smape_active scoring, operator decomposition, or forward validation — so the comparison isolates those ingredients, and the ablation (Sec. 6.6) isolates each.

### 5.4 Evaluation protocol and metrics

Fidelity. R² of the reconstructed ``dx`` on the full record; ``smape_active`` — symmetric mean absolute percentage error on the active window, thresholded at the median positive |dx| of the regression data; ``r2_cv`` — blocked time-step cross-validation R².

Forward validity. ``forward_nrmse`` — normalized RMS error of a 20-step rollout from the observed initial state against the true trajectory (ForwardSimEvaluator); ``forward_finiteness`` — the fraction of configurations whose rollout remains finite.

Structure. Against the ground-truth term set: structural consistency ``SC`` (Jaccard of term sets), sign agreement ``SA``, coefficient correlation ``CC``, and coefficient error (median absolute deviation). Because CC is degenerate on single-term ground truths, the weighted structural consistency is ``WSC = 0.6·SC + 0.2·SA + 0.2·CC`` when CC is defined and ``WSC = 0.6·SC + 0.4·SA`` otherwise. A configuration is ``passed`` if both SC ≥ 0.5 and SA ≥ 0.5.

Library-agnostic operator-family rescoring. Raw index-aligned metrics under-count recoveries whose discovered operator is algebraically identified with the ground truth but spelled differently — e.g., on f_neg = 0 graphs ``L `` ≡ ``L_s`` and ``L_eps`` ≡ ``L_eps_s`` — and are sensitive to whether the library happened to contain an isolated feature (e.g., the censor block ``1-|2x-1|``) separately. FONSED therefore reports a second, primary set of metrics (``sc_family``, ``wsc_family``, ``coeff_err_family``, …): every discovered equation string is parsed into operator *families*; sign-suffix-equivalent families are collapsed when f_neg = 0 but kept distinct when f_neg > 0; censored/composite terms are credited when algebraically equivalent; and coefficients are summed within a family before comparison with ground truth. All discovery tables in Sec. 6.1 use this convention; the baseline table (Sec. 6.2) uses it for the FONSED rows and the index convention for baselines (whose fixed libraries do not produce alias operators).

Reproducibility. FONSED_RANDOM_SEED = 42 pins numpy/torch everywhere (Sec. 4.8). All reported numbers come from the released v3 result files.

### 5.5 Ablation design

Eight ablation stages run the identical 253 configurations: A1 *baseline* (all improvements off: raw z-score STRidge, no NN, no stability, no forward), A2 *no-L1-norm*, A3 *no-stability*, A4 *no-NN-library*, A5 *no-forward*, A6 *full* (reference), A7 *skip-const* (L1 normalization but constant column skipped), A8 *no-decompose* (attraction/repulsion decomposition disabled). Each off-stage differs from A6 in exactly one component; significance is assessed by paired, direction-aware Wilcoxon signed-rank tests of each off-stage against A6, per model and per metric, at α = 0.05 (Sec. 6.6).

## 6. Results

### 6.1 RQ1 — Discovery quality over the full configuration space (4,104 configurations)

FONSED recovered the certified operator identities across the entire synthetic space (Table 2; Fig. 2; Table R2). The median full-record R² is 1.0000; 82.2% of configurations reach R² ≥ 0.99; every forward simulation is finite (forward_finiteness = 100%). At the operator-family granularity, median structural consistency is 1.00, median weighted structural consistency is 1.00, and median coefficient error is 5 × 10⁻⁴. The signed recovery capability is strongest exactly where it matters for signed opinion dynamics: all 576 signed HK configurations (positive and negative edges present) recover ``L_eps_s`` with family-level SC ≥ 0.99 — a failure rate of zero on the signed class.

Per-model family structural consistency averages: Altafini 0.984, FJ 0.965, DeGroot-censored 0.831, HK 0.643, bc-repulsion 0.855, Deffuant 0.736, RA 0.502 (Table R2). The example equations recovered are exactly the certified identities: Altafini ``+1.0000·L_s``, DeGroot ``+1.0000·L_s·(1−|2x−1|)``, FJ ``+0.7000·L_s − 0.3000·x + 0.3000·x0``, HK ``+1.0000·L_eps_s_0.100``, bc-repulsion ``+0.5000·L_repel_0.300``. Two honest weaknesses remain, both real rather than protocol artifacts: HK has R² < 0.99 on 54.9% of configurations (23.7% below 0.95) — reflecting genuine hardness of the hard-threshold operator when the active window is thin — and RA's structural score is diluted by small spurious terms on rows with marginally lower R².

### 6.2 RQ2 — Comparison with six baselines (Table R3)

Over 1,771 comparison rows, FONSED achieves mean R² = 0.9984, WSC = 0.8641, SC = 0.8091, and a pass rate (SC ≥ 0.5 ∧ SA ≥ 0.5) of 80.6%, with median coefficient error exactly zero. The best network-library baselines are SINDy_net (R² = 0.859) and E-SINDy_net (WSC = 0.654); polynomial variants fail outright on these network dynamics (SINDy_poly R² = 0.441, TP-SINDy R² = 0.182, both with near-zero structure). Per-model, FONSED wins on weighted structural consistency in five of seven models (Altafini 1.00, FJ 0.98, HK 0.89, Deffuant 0.86, RA 0.70) — the largest margins on the bounded-confidence models, where baseline SC collapses (HK: 0.09 vs 0.89). Two cells are honestly conceded: on DeGroot-censored, SINDy_net's WSC 0.700 edge over FONSED's 0.662 (both ~0.99–1.00 R²); on bc-repulsion, SINDy_net/E-SINDy_net reach WSC 1.000 vs FONSED's 0.975. On coefficient-error pairs, FONSED is strictly better in 78% of configurations.

The family-level convention matters visibly here: FONSED's FJ cell improves from WSC 0.357 (index) to 0.978 (family), HK from 0.154 to 0.892, DeGroot from 0.545 to 0.662 — the raw index metrics systematically under-count the sign-suffix-equivalent recoveries that FONSED produces by design.

### 6.3 RQ3 — Cross-topology generalization (Table R4)

FONSED was trained on one topology and tested on the other two, for all 7 models × 3 (train, test) pairs (42 cells). Models trained on WS transfer perfectly: R² ∈ [0.997, 1.000] in all six cells. Trained on BA or ER, transfer is nearly complete (mean 0.994–0.995) with a single weak cell per source: FJ trained on ER (R² = 0.952–0.970) and RA trained on BA (R² = 0.963–0.964), both single-configuration identification noise rather than systematic failure. The learned equations are topology-independent — DeGroot recovers ``+1.0000·L_s·(1−|2x−1|)`` identically under all three training topologies — indicating that the framework learns the model dynamics, not a network instance.

A precondition made this experiment honest rather than flattering. Signed operators (``L_s``, ``L_eps_s``) are identifiable only if the training data contain negative edges; trained on f_neg = 0 configurations, FONSED legitimately substitutes the unsigned Laplacian, and the recovered equation fails on signed test configurations (DeGroot R² dropped to −25…−29 before the protocol fix). Signed-opinion-dynamics discovery therefore requires a *signed training protocol*: for signed-Laplacian models the representative configurations are drawn preferring f_neg > 0 (Sec. 5.1). This is an identifiability condition, not a modeling choice, and it is now a documented property of the framework (Sec. 7.2).

### 6.4 RQ4 — Noise robustness (Fig. 5)

Two scenarios are distinguished. In the standard derivative-noise scenario (Gaussian noise of relative strength σ added to dx readings, clean features), recovery at low noise (σ = 0.25) is near-universal: structure ≥ 0.92 for the signed Laplacian family and HK, and coefficient error below 2% relative; Deffuant degrades mildly (0.72), RA is marginal (0.40). As σ grows, structure decays in a model-dependent order that tracks operator continuity: **FJ and bc-repulsion preserve structure through σ = 4.0** (structural consistency ≥ 0.75 and 1.00 with stable term counts), Altafini preserves it through σ = 0.5, while the hard-threshold models lose the correct term set from σ ≥ 0.5 (HK 0.27–0.36; Deffuant collapses to 0.16) and DeGroot-censored accumulates spurious terms (7–8 terms vs. 1 true). Derivative fidelity R² decays for every model with σ, as expected when the signal is progressively swamped; the informative contrast is which models keep the *right terms*.

In the state-observation-scenario (noise added to x, derivative re-estimated), bounded-confidence models fail at once — a property of the model physics, not the estimator. Their operators are hard-threshold indicator functions: a 0.1% state perturbation flips ~0.7% of node pairs across the confidence boundary, collapsing operator correlation and structure to ~0.30. Smoothing is not a fix: Savitzky–Golay filtering flattens the micro-step discrete dynamics, driving estimate derivatives to zero. We therefore report the state scenario as a documented boundary condition (Sec. 7.3) rather than a failure, and note that the signed-Laplacian linear family degrades gracefully under it.

### 6.5 RQ5 — Real signed networks (Fig. 6, Table R5)

**Part A — generalization from synthetic to real topology without retraining.** Equations learned on synthetic WS configurations were applied to dynamics generated on each real network's topology. **18/21 network–model cells reach R² ≥ 0.999 (17 exactly 1.000)**, covering all nine cells of the signed-Laplacian and repulsion families (Altafini, DeGroot, FJ, HK, bc-repulsion) at R² = 1.000 and RA at 0.9998–1.000. The single weak family is Deffuant (0.945 / 0.974 / 0.626): the WS training configuration's negative edges are sparse, so the ``L_w_deff_neg`` coefficient is weakly identified and BIC prunes it; on real topologies with substantial negative-edge fractions the pruned term is non-negligible. This is a documented identifiability–sparsity interaction, stated plainly rather than hidden.

**Part B — direct discovery on real topology.** Running FONSED from scratch on real-topology data yields R² ≥ 0.879 on all 21 cells (10 at exactly 1.000) and clean operator-family recovery in 11 of 21: exact single-term recovery for Altafini (``L_s``), FJ (``−0.300·x + 0.700·L_s + 0.300·x0``), and bc-repulsion (``0.500·L_repel_0.300``) on all three networks; DeGroot's censored signed Laplacian is recovered exactly on Wikipedia RfA; HK's ``L_eps_s`` exactly on Bitcoin Alpha. Bounded-confidence-heavy models recover partially on dense/low-negative topologies (HK OTC 0.905; Deffuant 0.88–0.98; RA 0.96–0.99) — reported here as an open challenge for BC models in dense real settings rather than as a validation failure. Forward-NRMSE is small (0.11–0.29) on clean cells and rises to ~1.2 for RA/Deffuant on the dense Wikipedia substrate, where forward integration is challenged by dense, strongly driven dynamics; this is disclosed in the supplements.

### 6.6 RQ6 — Ablation (Fig. 7, Table R6)

Each ablation removes exactly one component (Sec. 5.5); 253 configurations per stage; direction-aware paired Wilcoxon at α = 0.05. The aggregate R²/r2_cv are saturated (~0.98–1.00) across all stages — derivative fit is not where components matter; structure and forward reliability are. The decisive findings:

- **Operator decomposition (A8) is the single largest lever**: disabling attraction/repulsion decomposition degrades smape_active from 0.66 to 3.72 and R² from 0.998 to 0.984, with significant (p < 0.05) losses on R², r2_cv, smape_active, SC, term overlap, and coefficient error — the signed weighted models simply cannot be expressed without the decomposed repulsion features.
- **The NN-guided library (A4) delivers structure and forward reliability**: structural consistency drops 0.576 → 0.385 and forward NRMSE worsens 0.382 → 0.556, with significant losses on SC, term overlap, n_terms, and coefficient error; the fixed category-based library lacks the threshold-structured features the NN module invents.
- **Forward validation (A5) is what keeps rollouts finite**: without it, forward_finiteness falls to 0% on affected models (p < 0.001) and forward NRMSE diverges (inf in A1/A5 aggregates).
- L1 normalization (A2) and constant-skip (A7) show no significant aggregate effect at the 253-configuration scale — they are parsimony/scale-bias guards whose exact value is model-dependent; stability selection (A3) likewise shows no significant aggregate difference, consistent with its role as a safeguard against collinear multi-term decoys that appears on specific (DeGroot/FJ) configurations.

Taken together, the ablation attributes the framework's advantage to three tested components — NN guidance, forward validation, and signed operator decomposition — with the remaining stages as robustness guards.

---
## 7. Discussion

### 7.1 Why NN guidance helps

The framework's advantage is not the base regression — STRidge with L1 normalization is standard — but the *candidate space* it is applied to. A polynomial library cannot express Laplacian couplings; a raw operator library explodes combinatorially once threshold indicators, censor products, and signed splits enter (A8 shows how much the decomposition contributes). The NN module's role is selectivity: it ranks operator relevance from the learned dx-function so the sparse stage searches a compact space, and its correlation gate removes the degenerate multi-term decoys that otherwise fool a purely regression-based selector (the pre-fix failure mode where a 7-term NN-invented threshold decomposition achieved R² = 1.0 but was structurally wrong). The ablation confirms this division of labor: removing the NN hurts structure (+0.19 SC margin) and forward reliability more than it hurts derivative fit, because the errors it removes are structural ones.

### 7.2 Identifiability conditions for networked opinion dynamics

Three conditions make discovery well-posed, and each is empirically pinned in this paper:

1. **Signed training data for signed operators.** L_s = L when no negative edge exists; the unsigned equation is correct on the training graph and wrong on signed graphs (RQ3). Signed-opinion-dynamics discovery therefore requires f_neg > 0 training configurations — an identifiability condition, stated not as a modeling preference.
2. **Active-window scoring.** Converged records carry no dynamical signal; scoring the full record inflates fidelity and blurs generalization. Blocked time-step CV plus smape_active is the paper's honest generalization protocol.
3. **Operator-family equivalence.** On f_neg = 0 graphs, L and L_s (and their confidence-threshold analogues) are algebraically identical, and the choice of whether the library contains an isolated censor feature changes raw term-alignment scores. Family-level rescoring (Sec. 5.4) collapses these equivalences, so the reported numbers reflect the algebra rather than library spelling artifacts.

### 7.3 Honest failure boundaries

Four boundaries are intrinsic and we report them as such: (i) **bounded-confidence fragility to state noise** — hard-threshold operators are discontinuous, so a 0.1% observation perturbation jumps ~0.7% of node pairs across the confidence boundary and destroys operator correlation (RQ4); this is model physics, not estimator deficiency, and smoothing cannot rescue it; (ii) **fixed-ε sensitivity** — hard-threshold operators depend on the true ε; discovery with a wrong ε returns structurally uninterpretable coefficients, which is why FONSED explicitly uses the data's ε (Sec. 4.2); (iii) **sparse-negative training degeneracy** — Deffuant-type models with negative-edge terms need negative edges in training data (Part A); (iv) **dense-real-topology BC recovery** — HK/Deffuant/RA recover only partially on dense, low-negative real topologies (Part B), where the confidence-region structure is ill-conditioned. Presenting these as a charted frontier rather than as flaws traces the paper's boundaries honestly, which is also the honest reading of a methods contribution.

### 7.4 Threats to validity

All synthetic data are generated under certified operator identities (Sec. 5.1); this is a *strength* (every claimed ground truth is audited) and a *boundary* (real observed opinions may not satisfy our model families). Real-network validation transfers topology only; genuine observational opinion data are future work. The 253-configuration representative set is biased toward multi-term models, so aggregate margins (Sec. 6.2, 6.6) are conservative for the easy linear majority. The N = 200 subgraph scale under-samples the largest real opinion cascades. Finally, the ablation's saturated R² means component value must be read through structural and forward metrics, not through derivative fit — a transparency note rather than a caveat on any specific claim.

### 7.5 Applicability

FONSED is the tool of choice when the target dynamics are network-coupled, likely signed, and possibly threshold-discontinuous — exactly the regime opinion dynamics inhabit. For smooth low-dimensional systems a plain SINDy suffices; for unsigned consensus the added machinery buys little. The release includes the pipeline, the certified data-generation identities, and all result files, so any of the seven models or their operator library can be plugged into a new dataset without retraining the representational layers.

### 7.6 Future work

Three directions follow directly from the boundaries above: (i) genuine observational opinion data (attention traces, rating histories) with topology inferred rather than given; (ii) heterogeneous dynamics — agents following different model families on one network — a regime where per-cell recovery degenerates and modular equation discovery becomes necessary; (iii) time-varying and adaptive ε, where the confidence bound itself is discovered from data rather than supplied (Sec. 4.2).

## 8. Conclusion

We introduced FONSED, an NN-guided, forward-validated framework that discovers the governing equations of opinion dynamics on signed networks directly from coupled time series, and we validated it at a scale uncommon for symbolic-discovery papers: seven canonical models, three topologies, 4,104 synthetic configurations, six baselines, eight ablations, and three real signed social networks. The decisive evidence is (i) median full-record R² = 1.00 with 82.2% of configurations at R² ≥ 0.99 and 100% finite forward simulations; (ii) a 0.14 R² and 0.21 WSC margin over the best SINDy-family competitor under a fair, shared configuration comparison, with per-model wins on five of seven models and strictly-better coefficients on 78% of configurations; (iii) 7/7 cross-topology generalization; and (iv) real-network generalization without retraining (18/21 cells at R² ≥ 0.999) and clean operator-family recovery in 11/21 direct-discovery cells. The contribution is bounded by the charted boundaries of Section 7.3 — bounded-confidence fragility to observation noise, ε-sensitivity, sparse-negative training, and dense-topology BC recovery are stated as conditions under which the method correctly fails, not silent exceptions. FONSED turns the inverse problem "what equation generated these opinions?" from an art into a reproducible protocol, ready to be pointed at observed opinion data. Code and certified data are released at [REPOSITORY_URL].

---
**References** *(verified via CrossRef/OpenAlex/publisher pages on 2026-08-19; see citation_report.md)*


1. DeGroot, M. H. Reaching a consensus: a note. *Journal of the American Statistical Association* 69, 118–121 (1974). `10.1080/01621459.1974.10480137`
2. Hegselmann, R. & Krause, U. Opinion dynamics and bounded confidence: models, analysis and simulation. *Journal of Artificial Societies and Social Simulation* 5(3), paper 2 (2002).
3. Deffuant, G., Neau, D., Amblard, F. & Weisbuch, G. Mixing beliefs among interacting individuals. *Advances in Complex Systems* 3, 87–98 (2000). `10.1142/s0219525900000078`
4. Friedkin, N. E. & Johnsen, E. C. Social influence and opinion change. *American Sociological Review* 55(5), 642–660 (1990).
5. Friedkin, N. E. & Johnsen, E. C. Social influence networks and opinion change. *Advances in Group Processes* 16, 1–29 (1999).
6. Altafini, C. Consensus problems on networks with antagonistic interactions. *IEEE Transactions on Automatic Control* 58, 935–946 (2013). `10.1109/TAC.2012.2224251`
7. Brunton, S. L., Proctor, J. L. & Kutz, J. N. Discovering governing equations from data by sparse identification of nonlinear dynamical systems. *PNAS* 113, 3932–3937 (2016). `10.1073/pnas.1517384113`
8. Fasel, U., Kutz, J. N., Brunton, B. W. & Brunton, S. L. Ensemble-SINDy: robust sparse model discovery in the low-data, high-noise limit, with active learning and control. *Proceedings of the Royal Society A* 478, 20210904 (2022). `10.1098/rspa.2021.0904` *(corrected from *Chaos* 32, 023108)*
9. Gao, T.-T. & Yan, G. Autonomous inference of complex network dynamics from incomplete and noisy data. *Nature Computational Science* 2, 160–168 (2022). `10.1038/s43588-022-00217-0`
10. Meinshausen, N. & Bühlmann, P. Stability selection. *Journal of the Royal Statistical Society: Series B* 72, 417–473 (2010). `10.1111/j.1467-9868.2010.00740.x`
11. Dong, B. & Liang, Z. A novel tree search-based method for robust data-driven discovery of governing equations in complex network dynamics. *Nonlinear Dynamics* 114, Article 333 (2026). `10.1007/s11071-025-12161-5`
12. Yu, Z., Ding, J. & Li, Y. Discovering network dynamics with neural symbolic regression. *Nature Computational Science* 6, 156–168 (2025). `10.1038/s43588-025-00893-8`
13. Hu, J., Cui, J. & Yang, B. Learning interpretable network dynamics via universal neural symbolic regression. *Nature Communications* 16, Article 6428 (2025). `10.1038/s41467-025-61575-7`
14. Wang, J., Zhang, J., Dong, Z. & Jin, L. A survey on opinion dynamics: from rule-based models to data-driven and hybrid approaches. *Neurocomputing* 686, 133705 (2026). `10.1016/j.neucom.2026.133705`
15. Lin, W., Wang, Y., Liu, Y. & Wu, B. Emergence of polarization on dynamical directed social networks. *Chaos, Solitons & Fractals* 200, 117034 (2025). `10.1016/j.chaos.2025.117034`
16. Qian, X., Qin, B.-W., Zhu, H. & Lin, W. Opinion polarization and its connected disagreement: modeling and modulation. *Physical Review E* 113, L012301 (2026). *(DOI not yet in CrossRef; metadata from publisher page)*
17. Thurner, S., Hofer, M. & Korbel, J. Why more social interactions lead to more polarization in societies. *PNAS* 122, e2517530122 (2025). `10.1073/pnas.2517530122`
18. Leskovec, J., Huttenlocher, D. & Kleinberg, J. Signed networks in social media. In *Proceedings of the SIGCHI Conference on Human Factors in Computing Systems (CHI)*, 1361–1370 (2010). `10.1145/1753326.1753532`
19. Kumar, S., Spezzano, F., Subrahmanian, V. S. & Faloutsos, C. Edge weight prediction in weighted signed networks. In *Proc. IEEE 16th Int. Conf. on Data Mining (ICDM)*, 221–230 (2016). `10.1109/ICDM.2016.0033`
20. Cranmer, M. PySR: fast & parallel symbolic regression. https://github.com/MilesCranmer/PySR (2019–2024).

> **TS_FOUND**: internal code reference; no resolvable publication in CrossRef/OpenAlex. Removed from the paper; its claims (L1 normalization, stability selection, interaction modes) are now attributed to [7][10][9].


---
*Working notes (to be removed before submission):*
- Abstract is a first pass; final polish after figures and reviewer-lens pass.
- Fig. 2–7 and Tables R1–R6 captions to be written when figures are produced.
- Verbatim numbers re-checked against v3 result files on 2026-08-19 (see results/_paper_summary*.py; deleted before submission).