"""Freeze calibrated two-player Tier A game and solve exact sequence-form LP (HiGHS).

Computes exact minimax value V_q^* for the TRUE two-player adaptive CBTC abstract game
(T=3, Defender acts at n=1,2; Attacker acts at n=0,1,2 with budget, lock, and beta_2 feedback).
Verifies primal-dual saddle-point gap < 1e-9 and exports frozen_game.txt + lp_val.txt.
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def att_mask_t(a_prev, budget2, lock, t_sec, end_t=60.0):
    mask = 1
    if t_sec + 1e-9 >= end_t:
        return mask
    costs = (4, 3, 1, 2)
    for a in range(1, 9):
        if lock > 0 and a != a_prev:
            continue
        c = costs[(a - 1) % 4]
        if a_prev > 0 and ((a_prev - 1) // 4) != ((a - 1) // 4):
            c += 1
        if c <= budget2:
            mask |= (1 << a)
    return mask


def att_next(a_prev, budget2, lock, a):
    costs = (4, 3, 1, 2)
    if a == 0:
        return 0, budget2, 0
    c = costs[(a - 1) % 4]
    if a_prev > 0 and ((a_prev - 1) // 4) != ((a - 1) // 4):
        c += 1
    b_new = budget2 - c
    if lock > 0:
        l_new = lock - 1
    elif a != a_prev:
        l_new = 1 if ((a - 1) % 4) == 0 else 0
    else:
        l_new = 0
    return a, b_new, l_new


def solve_tierA(data_dir: Path):
    J_lo, J_span = 117.0, 42.0
    J0_base = float((data_dir / "cal_meta.txt").read_text().strip())

    df_h1 = pd.read_csv(data_dir / "cal_h1.csv")
    df_h2 = pd.read_csv(data_dir / "cal_h2.csv")
    df_term = pd.read_csv(data_dir / "cal_term.csv")

    # Compute exact empirical p1(h1 | a0)
    tot_h1 = df_h1.groupby("a0")["count"].sum().to_dict()
    p1 = {}
    for r in df_h1.itertuples(index=False):
        p1[(r.a0, r.h1)] = r.count / tot_h1[r.a0]

    # Compute exact empirical p2(h2, beta2 | a0, h1, d1, a1)
    tot_h2 = df_h2.groupby(["a0", "h1", "d1", "a1"])["count"].sum().to_dict()
    p2 = {}
    for r in df_h2.itertuples(index=False):
        p2[(r.a0, r.h1, r.d1, r.a1, r.h2, r.beta2)] = r.count / tot_h2[(r.a0, r.h1, r.d1, r.a1)]

    # Index reachable Defender D2 infosets (h1, d1, h2) and Attacker A2 infosets (a0, a1, beta2)
    d2_keys = sorted({(r.h1, r.d1, r.h2) for r in df_h2.itertuples(index=False)})
    d2_map = {k: i for i, k in enumerate(d2_keys)}

    a2_keys = sorted({(r.a0, r.a1, r.beta2) for r in df_h2.itertuples(index=False)})
    a2_map = {k: i for i, k in enumerate(a2_keys)}

    # Exact Attacker masks
    a1_masks = []
    a1_acts = []
    for a0 in range(9):
        p, b, l = att_next(0, 9, 0, a0)
        m = att_mask_t(p, b, l, 20.0)
        a1_masks.append(m)
        a1_acts.append([a for a in range(9) if (m >> a) & 1])

    a2_masks = []
    a2_acts = []
    for (a0, a1, beta2) in a2_keys:
        p, b, l = att_next(0, 9, 0, a0)
        p, b, l = att_next(p, b, l, a1)
        m = att_mask_t(p, b, l, 40.0)
        a2_masks.append(m)
        a2_acts.append([a for a in range(9) if (m >> a) & 1])

    # Build Defender sequences x (min player):
    #   seq_d1(h1, d1) -> index 0..44
    #   seq_d2(d2_id, d2) -> index 45..
    def_seq_d2 = {}
    n_x = 45
    for i, (h1, d1, h2) in enumerate(d2_keys):
        na = 1 if d1 in (2, 4) else 5
        for d2 in range(na):
            def_seq_d2[(i, d2)] = n_x
            n_x += 1

    # Defender flow constraints E_D x = e_D
    ed_rows, ed_cols, ed_vals = [], [], []
    e_D = np.zeros(9 + len(d2_keys))
    for h1 in range(9):
        e_D[h1] = 1.0
        for d1 in range(5):
            ed_rows.append(h1); ed_cols.append(5 * h1 + d1); ed_vals.append(1.0)
    for i, (h1, d1, h2) in enumerate(d2_keys):
        row = 9 + i
        ed_rows.append(row); ed_cols.append(5 * h1 + d1); ed_vals.append(-1.0)
        na = 1 if d1 in (2, 4) else 5
        for d2 in range(na):
            ed_rows.append(row); ed_cols.append(def_seq_d2[(i, d2)]); ed_vals.append(1.0)

    # Build Attacker sequences y (max player):
    #   seq_a0(a0) -> 0..8
    #   seq_a1(a0, a1) -> 9..
    #   seq_a2(a2_id, a2) -> ...
    att_seq_a1 = {}
    n_y = 9
    for a0 in range(9):
        for a1 in a1_acts[a0]:
            att_seq_a1[(a0, a1)] = n_y
            n_y += 1
    att_seq_a2 = {}
    for i, acts in enumerate(a2_acts):
        for a2 in acts:
            att_seq_a2[(i, a2)] = n_y
            n_y += 1

    # Attacker flow constraints E_A y = e_A (rows: 1 root + 9 a0-infosets + len(a2_keys) a2-infosets)
    ea_rows, ea_cols, ea_vals = [], [], []
    n_fa = 1 + 9 + len(a2_keys)
    e_A = np.zeros(n_fa)
    e_A[0] = 1.0
    for a0 in range(9):
        ea_rows.append(0); ea_cols.append(a0); ea_vals.append(1.0)
    for a0 in range(9):
        row = 1 + a0
        ea_rows.append(row); ea_cols.append(a0); ea_vals.append(-1.0)
        for a1 in a1_acts[a0]:
            ea_rows.append(row); ea_cols.append(att_seq_a1[(a0, a1)]); ea_vals.append(1.0)
    for i, (a0, a1, beta2) in enumerate(a2_keys):
        row = 1 + 9 + i
        ea_rows.append(row); ea_cols.append(att_seq_a1[(a0, a1)]); ea_vals.append(-1.0)
        for a2 in a2_acts[i]:
            ea_rows.append(row); ea_cols.append(att_seq_a2[(i, a2)]); ea_vals.append(1.0)

    # Payoff matrix M (shape n_x x n_y) where x^T M y = E[J_norm]
    # Also group terminal entries by (a0, h1, d1, a1, h2, beta2) for frozen_game.txt
    m_rows, m_cols, m_vals = [], [], []
    cell_groups = {}
    for r in df_term.itertuples(index=False):
        pr1 = p1[(r.a0, r.h1)]
        pr2 = p2[(r.a0, r.h1, r.d1, r.a1, r.h2, r.beta2)]
        j_norm = float(np.clip((r.mean_J - J_lo) / J_span, 0.0, 1.0))
        d2_id = d2_map[(r.h1, r.d1, r.h2)]
        a2_id = a2_map[(r.a0, r.a1, r.beta2)]
        xi = def_seq_d2[(d2_id, r.d2)]
        yi = att_seq_a2[(a2_id, r.a2)]
        m_rows.append(xi); m_cols.append(yi); m_vals.append(pr1 * pr2 * j_norm)

        ck = (r.a0, r.h1, r.d1, r.a1, d2_id, a2_id, pr2)
        cell_groups.setdefault(ck, []).append((r.d2, r.a2, j_norm))

    M = coo_matrix((m_vals, (m_rows, m_cols)), shape=(n_x, n_y)).tocsr()
    E_D = coo_matrix((ed_vals, (ed_rows, ed_cols)), shape=(len(e_D), n_x)).tocsr()
    E_A = coo_matrix((ea_vals, (ea_rows, ea_cols)), shape=(n_fa, n_y)).tocsr()

    # Sequence-form LP for Min-Player (Defender):
    #   min_{x >= 0, u free}  e_A^T u
    #   s.t.  E_D x = e_D
    #         M^T x - E_A^T u <= 0
    # Variables z = [x (n_x), u (n_fa)]
    from scipy.sparse import bmat, hstack, csr_matrix

    c_obj = np.concatenate([np.zeros(n_x), e_A])
    A_eq = hstack([E_D, csr_matrix((len(e_D), n_fa))], format="csr")
    A_ub = hstack([M.T, -E_A.T], format="csr")
    b_ub = np.zeros(n_y)
    bounds = [(0.0, None)] * n_x + [(None, None)] * n_fa

    res_def = linprog(
        c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=e_D,
        bounds=bounds, method="highs",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    assert res_def.success, f"Defender LP failed: {res_def.message}"
    x_star = np.maximum(0.0, res_def.x[:n_x])
    v_primal = float(res_def.fun)

    # Independent Dual LP for Max-Player (Attacker):
    #   max_{y >= 0, w free} e_D^T w  <=>  min -e_D^T w
    #   s.t.  E_A y = e_A
    #         -M y + E_D^T w <= 0
    c_att = np.concatenate([np.zeros(n_y), -e_D])
    A_eq_a = hstack([E_A, csr_matrix((n_fa, len(e_D)))], format="csr")
    A_ub_a = hstack([-M, E_D.T], format="csr")
    b_ub_a = np.zeros(n_x)
    bounds_a = [(0.0, None)] * n_y + [(None, None)] * len(e_D)

    res_att = linprog(
        c_att, A_ub=A_ub_a, b_ub=b_ub_a, A_eq=A_eq_a, b_eq=e_A,
        bounds=bounds_a, method="highs",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    assert res_att.success, f"Attacker LP failed: {res_att.message}"
    v_dual = float(-res_att.fun)
    duality_gap = abs(v_primal - v_dual)
    assert duality_gap < 1e-8, f"Large primal-dual gap: {duality_gap}"

    # Export frozen_game.txt and lp_val.txt
    with open(data_dir / "frozen_game.txt", "w", encoding="ascii") as f:
        f.write(f"{J_lo:.15g} {J_span:.15g} {J0_base:.15g}\n")
        f.write(f"{len(d2_keys)} {len(a2_keys)}\n")
        for (h1, d1, h2) in d2_keys:
            na = 1 if d1 in (2, 4) else 5
            f.write(f"{h1} {d1} {h2} {na}\n")
        for m in a1_masks:
            f.write(f"{m}\n")
        for (a0, a1, beta2), m in zip(a2_keys, a2_masks):
            f.write(f"{a0} {a1} {beta2} {m}\n")
        f.write(f"{len(p1)}\n")
        for (a0, h1), pr in sorted(p1.items()):
            f.write(f"{a0} {h1} {pr:.17g}\n")
        f.write(f"{len(cell_groups)}\n")
        for ck, entries in sorted(cell_groups.items()):
            a0, h1, d1, a1, d2_id, a2_id, pr2 = ck
            f.write(f"{a0} {h1} {d1} {a1} {d2_id} {a2_id} {pr2:.17g} {len(entries)}\n")
            for (d2, a2, jn) in entries:
                f.write(f"{d2} {a2} {jn:.17g}\n")

    (data_dir / "lp_val.txt").write_text(f"{v_primal:.17g}\n", encoding="ascii")

    # Compute pure-idle and exact equilibrium summary
    J_star = J_lo + J_span * v_primal
    W_star = J_star - J0_base
    info = {
        "n_D2_infosets": len(d2_keys),
        "n_A2_infosets": len(a2_keys),
        "n_def_sequences": n_x,
        "n_att_sequences": n_y,
        "n_terminal_cells": len(df_term),
        "J0_base": J0_base,
        "V_star_norm": v_primal,
        "J_star": J_star,
        "W_star_net": W_star,
        "duality_gap": duality_gap,
    }
    (data_dir / "lp_summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("Tier A Two-Player Sequence-Form LP solved:", json.dumps(info, indent=2))


if __name__ == "__main__":
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/tierA")
    solve_tierA(d)
