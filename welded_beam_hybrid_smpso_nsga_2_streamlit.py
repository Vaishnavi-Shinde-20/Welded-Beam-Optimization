"""
Welded Beam Optimization — Hybrid SMPSO + NSGA-II (Educational, Corrected)

Features:
- Full problem formulation (cost, constraints, bounds) from the PDF.
- SMPSO (exploration) followed by NSGA-II (refinement).
- Early stopping with shape-safe comparisons (fixes broadcasting ValueError).
- Simple readable implementations (suitable for teaching / viva).
- Streamlit GUI for inputs and results.

How to run:
1. Install required packages:
   pip install streamlit numpy pandas matplotlib

2. Run:
   streamlit run WeldedBeam_Hybrid_SMPSONSGA2_readable.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

# ----------------------------
# Problem constants (from PDF)
# ----------------------------
E = 30e6       # psi
G = 12e6       # psi
L = 14.0       # in
tau_max = 13600.0
sigma_max = 30000.0
delta_max = 0.25
P = 6000.0
C1 = 0.10471
C2 = 0.04811
C3 = 1.0

# Variable bounds (weld/beam dimensions)
BOUNDS = [(0.1, 2.0),   # x1: weld throat (h) in
          (0.1, 10.0),  # x2: weld length (l) in
          (0.1, 10.0),  # x3: beam height (t) in
          (0.1, 2.0)]   # x4: beam thickness (b) in

# ----------------------------
# Objective functions
# ----------------------------
def cost_fn(x):
    """Total cost (weld + beam material)."""
    x1, x2, x3, x4 = x
    V_weld = x1**2 * x2
    V_bar = x3 * x4 * (L + x2)
    return (C1 + C3) * V_weld + C2 * V_bar

def volume_fn(x):
    """Total volume (weld + beam). Proportional to weight if density is constant."""
    x1, x2, x3, x4 = x
    V_weld = x1**2 * x2
    V_bar = x3 * x4 * (L + x2)
    return V_weld + V_bar

def weld_area_fn(x):
    """Weld area (simple proxy) - x1 * x2."""
    x1, x2, _, _ = x
    return x1 * x2

# ----------------------------
# Constraint functions
# Return g(x) array where g_i <= 0 means satisfied
# ----------------------------
def constraint_values(x):
    x1, x2, x3, x4 = x
    # shear component due to direct shear
    tau_d = P / (np.sqrt(2) * x1 * x2)
    # bending moment at the weld root
    M = P * (L + x2 / 2.0)
    R = np.sqrt((x2**2)/4.0 + ((x1 + x3)/2.0)**2)
    # approximate torsional constant J used in benchmark
    J = 2.0 * (x1 * x2 * np.sqrt(2.0) * ((x2**2)/12.0 + ((x1 + x3)/2.0)**2))
    # additional shear contribution from bending
    # guard division by zero theoretically by relying on bounds (x1,x2>=0.1)
    tau_dd = M * R / J
    tau = np.sqrt(tau_d**2 + 2.0 * tau_d * tau_dd * (x2/2.0)/R + tau_dd**2)
    g1 = tau - tau_max

    # bending stress in beam
    sigma = 6.0 * P * L / (x4 * x3**2)
    g2 = sigma - sigma_max

    # weld thickness must be <= beam thickness: x1 - x4 <= 0
    g3 = x1 - x4

    # cost-related constraint (from the PDF): C1*x1^2 + C2*x3*x4*(L+x2) - 5 <= 0
    g4 = C1 * x1**2 + C2 * x3 * x4 * (L + x2) - 5.0

    # minimum weld thickness constraint (0.125 - x1 <= 0 ensures x1 >= 0.125)
    g5 = 0.125 - x1

    # deflection constraint, delta - delta_max <= 0
    delta = 4.0 * P * L**3 / (E * x4 * x3**3)
    g6 = delta - delta_max

    # buckling constraint: P - Pc <= 0
    # compute Pc carefully to avoid negative sqrt arguments (use max(0, ...))
    term_inside = max(0.0, x3**2 * x4**6 / 36.0)
    Pc = 4.013 * E / L**2 * np.sqrt(term_inside) * (1 - (x3 / (2.0 * L)) * np.sqrt(E / (4.0 * G)))
    g7 = P - Pc

    return np.array([g1, g2, g3, g4, g5, g6, g7])

def total_constraint_violation(x):
    """Sum of positive parts of constraints — zero means feasible."""
    g = constraint_values(x)
    return float(np.sum(np.maximum(0.0, g)))

def is_feasible(x):
    g = constraint_values(x)
    return np.all(g <= 1e-9)

# ----------------------------
# Dominance and selection utilities
# ----------------------------
def dominates(a_obj, a_cv, b_obj, b_cv):
    """
    Return True if solution a dominates solution b.
    Feasible solutions (cv==0) dominate infeasible ones.
    If both feasible: Pareto dominance (<= in all, < in at least one).
    If both infeasible: smaller total constraint violation is better.
    """
    if a_cv == 0 and b_cv > 0:
        return True
    if a_cv > 0 and b_cv == 0:
        return False
    if a_cv > 0 and b_cv > 0:
        return a_cv < b_cv
    # both feasible: Pareto dominance (minimization)
    not_worse = np.all(a_obj <= b_obj)
    strictly_better = np.any(a_obj < b_obj)
    return not_worse and strictly_better

def nondominated_sort(pop_objs, pop_cv):
    """
    Simple nondominated sorting (returns list of fronts as lists of indices).
    pop_objs: array (N, m)
    pop_cv: array (N,)
    """
    N = len(pop_objs)
    S = [[] for _ in range(N)]
    n = [0] * N
    fronts = [[]]
    for p in range(N):
        for q in range(N):
            if p == q:
                continue
            if dominates(pop_objs[p], pop_cv[p], pop_objs[q], pop_cv[q]):
                S[p].append(q)
            elif dominates(pop_objs[q], pop_cv[q], pop_objs[p], pop_cv[p]):
                n[p] += 1
        if n[p] == 0:
            fronts[0].append(p)
    i = 0
    while i < len(fronts) and fronts[i]:
        next_front = []
        for p in fronts[i]:
            for q in S[p]:
                n[q] -= 1
                if n[q] == 0:
                    next_front.append(q)
        i += 1
        fronts.append(next_front)
    # remove the last empty front
    if len(fronts) and not fronts[-1]:
        fronts.pop()
    return fronts

def crowding_distance(objs):
    """
    Compute crowding distance for a front (objs: (n,m) array).
    """
    objs = np.array(objs)
    n, m = objs.shape
    dist = np.zeros(n)
    if n == 0:
        return dist
    for j in range(m):
        idx = np.argsort(objs[:, j])
        dist[idx[0]] = np.inf
        dist[idx[-1]] = np.inf
        fmin = objs[idx[0], j]
        fmax = objs[idx[-1], j]
        if fmax - fmin == 0:
            continue
        for k in range(1, n - 1):
            dist[idx[k]] += (objs[idx[k + 1], j] - objs[idx[k - 1], j]) / (fmax - fmin)
    return dist

# ----------------------------
# Genetic operators (simple educational versions)
# ----------------------------
def blend_crossover(a, b, alpha=0.5):
    """BLX-alpha crossover between 2 parents a and b (1D arrays)."""
    a = np.array(a); b = np.array(b)
    child1 = np.empty_like(a); child2 = np.empty_like(a)
    for i in range(len(a)):
        d = abs(a[i] - b[i])
        low = min(a[i], b[i]) - alpha * d
        high = max(a[i], b[i]) + alpha * d
        child1[i] = np.random.uniform(low, high)
        child2[i] = np.random.uniform(low, high)
    return child1, child2

def gaussian_mutation(x, prob=0.2, sigma=0.1):
    """Gaussian mutation with per-gene probability 'prob' and relative sigma."""
    x = np.array(x, dtype=float)
    for i in range(len(x)):
        if np.random.rand() < prob:
            span = BOUNDS[i][1] - BOUNDS[i][0]
            x[i] += np.random.normal(0.0, sigma * span)
            x[i] = np.clip(x[i], BOUNDS[i][0], BOUNDS[i][1])
    return x

# ----------------------------
# Archive update (non-dominated set)
# ----------------------------
def update_archive(candidates, archive, archive_size):
    """
    Merge candidates and existing archive and keep non-dominated set limited by archive_size.
    Each element in candidates/archive is (x, obj_array, cv)
    """
    merged = archive + candidates
    objs = [m[1] for m in merged]
    cvs = [m[2] for m in merged]
    N = len(merged)
    is_nd = [True] * N
    for i in range(N):
        if not is_nd[i]:
            continue
        for j in range(N):
            if i == j:
                continue
            if dominates(merged[j][1], merged[j][2], merged[i][1], merged[i][2]):
                is_nd[i] = False
                break
    nd = [merged[i] for i in range(N) if is_nd[i]]
    # if too many non-dominated solutions, prune using crowding distance
    if len(nd) <= archive_size:
        return nd
    obs = np.array([x[1] for x in nd])
    cd = crowding_distance(obs)
    order = np.argsort(-cd)  # keep highest crowding distance first
    nd2 = [nd[i] for i in order[:archive_size]]
    return nd2

# ----------------------------
# SMPSO (educational, with early stopping and shape-safe comparison)
# ----------------------------
def smpso(pop_size=60, iterations=200, archive_size=150, w=0.4, c1=1.5, c2=1.5,
          objectives=['cost', 'weight'], early_stop=True, max_no_improve=20, progress_callback=None):
    """
    Educational SMPSO implementation:
    - pop_size: number of particles
    - iterations: max iterations
    - archive_size: size of external archive
    - objectives: list ['cost','weight', ...] mapping to compute functions
    - early_stop: whether to stop if archive doesn't change
    - max_no_improve: iterations of no-improvement before stopping
    - progress_callback: optional function(progress_index, total) for UI progress
    """
    dim = 4
    # init population uniformly in bounds
    pop = np.array([[np.random.uniform(BOUNDS[j][0], BOUNDS[j][1]) for j in range(dim)] for _ in range(pop_size)])
    vel = np.zeros_like(pop)
    pbest = pop.copy()
    # evaluate pbest
    pbest_objs = np.array([compute_objectives(ind, objectives) for ind in pbest])
    pbest_cv = np.array([total_constraint_violation(ind) for ind in pbest])

    archive = []
    prev_archive_objs = None
    no_improve_count = 0

    for it in range(iterations):
        # update each particle
        for i in range(pop_size):
            # choose leader from archive or random pbest if archive empty
            if archive:
                leader = archive[np.random.randint(len(archive))][0]
            else:
                leader = pbest[np.random.randint(pop_size)]

            r1 = np.random.rand(dim)
            r2 = np.random.rand(dim)
            vel[i] = w * vel[i] + c1 * r1 * (pbest[i] - pop[i]) + c2 * r2 * (leader - pop[i])

            # clamp velocities to 20% of variable span to avoid huge jumps
            for d in range(dim):
                vmax = 0.2 * (BOUNDS[d][1] - BOUNDS[d][0])
                vel[i, d] = np.clip(vel[i, d], -vmax, vmax)

            # update position and clip to bounds
            pop[i] = np.clip(pop[i] + vel[i], [b[0] for b in BOUNDS], [b[1] for b in BOUNDS])

            # evaluate
            obj_i = compute_objectives(pop[i], objectives)
            cv_i = total_constraint_violation(pop[i])

            # update personal best using dominance rule
            if dominates(obj_i, cv_i, pbest_objs[i], pbest_cv[i]):
                pbest[i] = pop[i].copy()
                pbest_objs[i] = obj_i.copy()
                pbest_cv[i] = cv_i

        # create candidate list (pop + pbest)
        candidates = [(pop[i].copy(), compute_objectives(pop[i], objectives), total_constraint_violation(pop[i])) for i in range(pop_size)]
        candidates += [(pbest[i].copy(), pbest_objs[i].copy(), pbest_cv[i]) for i in range(pop_size)]

        # update archive
        archive = update_archive(candidates, archive, archive_size)

        # Early stopping: compare archives in a shape-safe manner
        if early_stop:
            cur_archive_objs = np.array([a[1] for a in archive]) if archive else np.empty((0, len(objectives)))
            if prev_archive_objs is not None and cur_archive_objs.size > 0 and prev_archive_objs.size > 0:
                # Compare sorted (flattened) arrays up to min length to avoid broadcasting mismatch
                cur_sorted = np.sort(cur_archive_objs.ravel())
                prev_sorted = np.sort(prev_archive_objs.ravel())
                min_len = min(cur_sorted.size, prev_sorted.size)
                if min_len == 0:
                    diff = np.inf
                else:
                    diff = np.mean(np.abs(cur_sorted[:min_len] - prev_sorted[:min_len]))
                if diff < 1e-8:
                    no_improve_count += 1
                else:
                    no_improve_count = 0
                if no_improve_count >= max_no_improve:
                    # early stop
                    # print for debugging if needed; in Streamlit we show progress separately
                    break
            # update previous
            if cur_archive_objs.size > 0:
                prev_archive_objs = cur_archive_objs.copy()

        # update progress UI occasionally
        if progress_callback is not None:
            # call progress_callback with current iteration (1-based) and total iterations
            progress_callback(it + 1, iterations)

    return archive

# ----------------------------
# NSGA-II (educational implementation)
# ----------------------------
def tournament_select(pop, pop_objs, pop_cvs, k=2):
    """Binary tournament selection using dominance; used inside nsga2."""
    N = len(pop)
    inds = np.random.choice(N, size=k, replace=False)
    best = inds[0]
    for idx in inds[1:]:
        if dominates(pop_objs[idx], pop_cvs[idx], pop_objs[best], pop_cvs[best]):
            best = idx
        elif pop_cvs[idx] == pop_cvs[best] and np.all(pop_objs[idx] == pop_objs[best]):
            if np.random.rand() < 0.5:
                best = idx
    return pop[best].copy()


def nsga2(init_pop, pop_size=100, generations=200, objectives=['cost','weight'], cx_prob=0.9, mut_prob=0.2, early_stop=True, max_no_improve=25, progress_callback=None):
    """
    Simple NSGA-II:
    - init_pop: list of solutions to seed the population (list of arrays)
    - pop_size: population size
    - generations: number of generations (max)
    - objectives: objective list
    - returns pareto list [(x, obj, cv), ...]
    """
    dim = 4
    # seed the population with init_pop, fill remaining randomly
    pop = [np.array(x) for x in init_pop]
    while len(pop) < pop_size:
        pop.append(np.array([np.random.uniform(BOUNDS[j][0], BOUNDS[j][1]) for j in range(dim)]))

    prev_front0 = None
    no_improve = 0

    for gen in range(generations):
        # evaluate population
        pop_array = np.vstack(pop)
        pop_objs = np.array([compute_objectives(ind, objectives) for ind in pop_array])
        pop_cvs = np.array([total_constraint_violation(ind) for ind in pop_array])

        # create offspring population
        offspring = []
        while len(offspring) < pop_size:
            parent_a = tournament_select(pop, pop_objs, pop_cvs)
            parent_b = tournament_select(pop, pop_objs, pop_cvs)
            if np.random.rand() < cx_prob:
                child1, child2 = blend_crossover(parent_a, parent_b)
            else:
                child1, child2 = parent_a.copy(), parent_b.copy()
            child1 = gaussian_mutation(child1, prob=mut_prob)
            child2 = gaussian_mutation(child2, prob=mut_prob)
            offspring.append(child1)
            if len(offspring) < pop_size:
                offspring.append(child2)

        # combine and select next generation
        combined = pop + offspring
        combined_array = np.vstack(combined)
        comb_objs = np.array([compute_objectives(ind, objectives) for ind in combined_array])
        comb_cvs = np.array([total_constraint_violation(ind) for ind in combined_array])

        fronts = nondominated_sort(comb_objs, comb_cvs)
        new_pop = []
        for front in fronts:
            if len(new_pop) + len(front) > pop_size:
                # fill remaining slots using crowding distance
                front_objs = comb_objs[front]
                cd = crowding_distance(front_objs)
                idx_sorted = np.argsort(-cd)
                for idx in idx_sorted:
                    if len(new_pop) < pop_size:
                        new_pop.append(combined[front[idx]])
                    else:
                        break
                break
            else:
                for idx in front:
                    new_pop.append(combined[idx])
        pop = new_pop

        # early stopping based on front-0 stabilization
        if early_stop:
            pop_array = np.vstack(pop)
            pop_objs = np.array([compute_objectives(ind, objectives) for ind in pop_array])
            pop_cvs = np.array([total_constraint_violation(ind) for ind in pop_array])
            fronts = nondominated_sort(pop_objs, pop_cvs)
            front0 = np.array([pop_objs[i] for i in fronts[0]])
            if prev_front0 is not None and front0.size > 0 and prev_front0.size > 0:
                # shape-safe compare
                cur_sorted = np.sort(front0.ravel())
                prev_sorted = np.sort(prev_front0.ravel())
                min_len = min(cur_sorted.size, prev_sorted.size)
                if min_len == 0:
                    diff = np.inf
                else:
                    diff = np.mean(np.abs(cur_sorted[:min_len] - prev_sorted[:min_len]))
                if diff < 1e-8:
                    no_improve += 1
                else:
                    no_improve = 0
                if no_improve >= max_no_improve:
                    break
            if front0.size > 0:
                prev_front0 = front0.copy()

        if progress_callback is not None:
            progress_callback(gen + 1, generations)

    # return the final Pareto (front-0)
    pop_array = np.vstack(pop)
    pop_objs = np.array([compute_objectives(ind, objectives) for ind in pop_array])
    pop_cvs = np.array([total_constraint_violation(ind) for ind in pop_array])
    fronts = nondominated_sort(pop_objs, pop_cvs)
    pareto = [(pop[i], pop_objs[i].copy(), float(pop_cvs[i])) for i in fronts[0]]
    return pareto

# ----------------------------
# Utility: map objective names to functions for convenience
# ----------------------------
def compute_objectives(x, objectives):
    """Return numpy array of objective values in the order of 'objectives' list."""
    vals = []
    for obj in objectives:
        if obj == 'cost':
            vals.append(cost_fn(x))
        elif obj in ('weight', 'volume'):
            vals.append(volume_fn(x))
        elif obj == 'weld_area':
            vals.append(weld_area_fn(x))
        else:
            raise ValueError(f"Unknown objective: {obj}")
    return np.array(vals)

# ----------------------------
# Streamlit GUI
# ----------------------------
st.set_page_config(page_title='Welded Beam Hybrid Optimization (Readable)', layout='wide')
st.title('Welded Beam Optimization — Hybrid SMPSO + NSGA-II (Readable)')

with st.sidebar:
    st.header('Problem & Objectives')
    obj_options = st.multiselect('Select objectives to minimize (1-3):',
                                 ['cost', 'weight', 'weld_area'],
                                 default=['cost', 'weight'])
    st.markdown('**Fixed physical parameters (from PDF)**')
    st.write(f'E = {E:.1e} psi, G = {G:.1e} psi, L = {L} in, P = {P} lb')
    st.write(f'tau_max={tau_max}, sigma_max={sigma_max}, delta_max={delta_max}')

    st.header('SMPSO hyperparameters (smaller defaults for speed)')
    sm_pop = st.number_input('SMPSO population', min_value=8, max_value=400, value=40)
    sm_iter = st.number_input('SMPSO iterations', min_value=1, max_value=2000, value=80)
    sm_archive = st.number_input('SMPSO archive size', min_value=10, max_value=2000, value=120)

    st.header('NSGA-II hyperparameters')
    ns_pop = st.number_input('NSGA-II population size', min_value=8, max_value=1000, value=80)
    ns_gen = st.number_input('NSGA-II generations', min_value=1, max_value=2000, value=80)

    st.header('Operators')
    st.write('Crossover: BLX-alpha; Mutation: Gaussian')
    run_button = st.button('Run hybrid optimization')

# Design variable bounds table
st.subheader('Design variable bounds')
bounds_df = pd.DataFrame({
    'variable': ['x1 (weld width, inch)', 'x2 (weld length, inch)', 'x3 (beam height, inch)', 'x4 (beam thickness, inch)'],
    'lower': [b[0] for b in BOUNDS],
    'upper': [b[1] for b in BOUNDS]
})
st.table(bounds_df)

# Direct evaluation inputs
st.subheader('Evaluate a specific design (h, l, t, b) — all in inches')
col1, col2, col3, col4 = st.columns(4)
with col1:
    x1_val = st.number_input('h (x1, inch)', min_value=float(BOUNDS[0][0]), max_value=float(BOUNDS[0][1]), value=float((BOUNDS[0][0]+BOUNDS[0][1])/2.0))
with col2:
    x2_val = st.number_input('l (x2, inch)', min_value=float(BOUNDS[1][0]), max_value=float(BOUNDS[1][1]), value=float((BOUNDS[1][0]+BOUNDS[1][1])/2.0))
with col3:
    x3_val = st.number_input('t (x3, inch)', min_value=float(BOUNDS[2][0]), max_value=float(BOUNDS[2][1]), value=float((BOUNDS[2][0]+BOUNDS[2][1])/2.0))
with col4:
    x4_val = st.number_input('b (x4, inch)', min_value=float(BOUNDS[3][0]), max_value=float(BOUNDS[3][1]), value=float((BOUNDS[3][0]+BOUNDS[3][1])/2.0))

if st.button('Evaluate this design'):
    x = np.array([x1_val, x2_val, x3_val, x4_val], dtype=float)
    g = constraint_values(x)
    feasible = bool(np.all(g <= 1e-9))
    current_objs = obj_options if len(obj_options) > 0 else ['cost', 'weight']
    fvals = compute_objectives(x, current_objs)
    st.write('Objectives (lower is better):')
    st.dataframe(pd.DataFrame([{current_objs[i]: float(fvals[i]) for i in range(len(current_objs))}]))
    st.write('Constraints g(x) ≤ 0 (negative/small ≤ 0 means satisfied):')
    st.dataframe(pd.DataFrame([{
        'g1_tau-τmax': float(g[0]),
        'g2_sigma-σmax': float(g[1]),
        'g3_h-b≤0': float(g[2]),
        'g4_cost≤5': float(g[3]),
        'g5_min_h(0.125)': float(g[4]),
        'g6_delta-δmax': float(g[5]),
        'g7_P-Pc≤0': float(g[6]),
    }]))
    if feasible:
        st.success('Feasible')
    else:
        st.error('Not feasible')

# Keep history in session to display results later
if 'history' not in st.session_state:
    st.session_state.history = None

# Helper for progress bar updates
def make_progress_updater(progress_bar, status_text):
    def updater(i, total):
        frac = min(1.0, float(i)/float(total))
        progress_bar.progress(frac)
        status_text.text(f'Progress: {i}/{total}')
    return updater

# Run hybrid when user presses the button
if run_button:
    # objectives fallback
    objectives_list = obj_options if len(obj_options) > 0 else ['cost', 'weight']

    t0 = time.time()
    st.info('Running SMPSO (exploration)...')
    progress_bar = st.progress(0.0)
    status = st.empty()
    updater = make_progress_updater(progress_bar, status)

    # Run SMPSO
    archive = smpso(pop_size=int(sm_pop), iterations=int(sm_iter), archive_size=int(sm_archive),
                    w=0.4, c1=1.5, c2=1.5, objectives=objectives_list,
                    early_stop=True, max_no_improve=15, progress_callback=updater)
    st.success(f'SMPSO finished — archive size: {len(archive)}')

    # Prepare seed population for NSGA-II
    if archive:
        seed_pop = [item[0] for item in archive]
    else:
        # if archive empty (rare), generate a few random seeds
        seed_pop = [np.array([np.random.uniform(b[0], b[1]) for b in BOUNDS]) for _ in range(min(10, int(ns_pop)))]

    st.info('Refining archive with NSGA-II...')
    progress_bar2 = st.progress(0.0)
    status2 = st.empty()
    updater2 = make_progress_updater(progress_bar2, status2)

    pareto = nsga2(init_pop=seed_pop, pop_size=int(ns_pop), generations=int(ns_gen),
                   objectives=objectives_list, cx_prob=0.9, mut_prob=0.2,
                   early_stop=True, max_no_improve=12, progress_callback=updater2)

    st.success(f'NSGA-II finished — Pareto front size: {len(pareto)}')
    t1 = time.time()
    st.write(f'Elapsed time: {t1 - t0:.1f} s')

    # Save to session
    st.session_state.history = {'archive': archive, 'pareto': pareto, 'objectives': objectives_list}

# If results exist show them
if st.session_state.history:
    pareto = st.session_state.history['pareto']
    objectives_list = st.session_state.history['objectives']
    # build dataframe for pareto
    rows = []
    for x, obj, cv in pareto:
        feasible = (cv == 0.0)
        row = {'x1': float(x[0]), 'x2': float(x[1]), 'x3': float(x[2]), 'x4': float(x[3]),
               'feasible': feasible, 'cv': float(cv)}
        for i in range(len(obj)):
            row[f'O_{i+1}'] = float(obj[i])
        rows.append(row)
    df = pd.DataFrame(rows)
    st.subheader('Pareto front (final non-dominated set)')
    st.write('Feasible solutions are flagged. O_1... correspond to selected objectives in order.')
    st.dataframe(df.sort_values(['feasible', 'O_1'], ascending=[False, True]))

    # Plot first two objectives if available
    if len(objectives_list) >= 2 and len(pareto) > 0:
        fig, ax = plt.subplots()
        xvals = [p[1][0] for p in pareto]
        yvals = [p[1][1] for p in pareto]
        colors = ['green' if p[2] == 0 else 'red' for p in pareto]
        ax.scatter(xvals, yvals, c=colors)
        ax.set_xlabel(objectives_list[0])
        ax.set_ylabel(objectives_list[1])
        ax.set_title('Pareto front in objective space')
        st.pyplot(fig)
    else:
        st.write('Need at least two objectives to plot Pareto front.')

    # All feasible solutions discovered (from archive + pareto)
    all_solutions = []
    for x, obj, cv in st.session_state.history['archive']:
        all_solutions.append((x, obj, cv))
    for x, obj, cv in st.session_state.history['pareto']:
        all_solutions.append((x, obj, cv))

    # Make unique by rounded variable tuple to avoid duplicates
    uniq = {}
    for x, obj, cv in all_solutions:
        key = tuple(np.round(x, 8))
        if key not in uniq or (cv < uniq[key][2]):
            uniq[key] = (x, obj, cv)
    feasible_rows = []
    for k, v in uniq.items():
        x, obj, cv = v
        if float(cv) == 0.0:
            row = {'x1': float(x[0]), 'x2': float(x[1]), 'x3': float(x[2]), 'x4': float(x[3])}
            for i in range(len(obj)):
                row[f'O_{i+1}'] = float(obj[i])
            feasible_rows.append(row)
    st.subheader('All feasible solutions discovered')
    if feasible_rows:
        st.dataframe(pd.DataFrame(feasible_rows))
    else:
        st.write('No fully feasible solution found (within numerical tolerance).')

    # Best feasible by first objective
    st.markdown('### Best feasible solution by first objective (O_1)')
    feasible_df = df[df['feasible'] == True]
    if not feasible_df.empty:
        best = feasible_df.sort_values('O_1').iloc[0]
        st.json({
            'x1': float(best['x1']), 'x2': float(best['x2']), 'x3': float(best['x3']), 'x4': float(best['x4']),
            'objectives': {objectives_list[i]: float(best[f'O_{i+1}']) for i in range(len(objectives_list))}
        })
    else:
        st.write('No feasible solution to present as best.')

st.markdown('---')
st.write('Notes: This is the readable, corrected implementation of the hybrid SMPSO + NSGA-II approach. '
         'For speed, reduce populations/iterations or implement numba/pymoo versions. '
         'The early-stopping logic has been made shape-safe to avoid broadcasting errors.')

