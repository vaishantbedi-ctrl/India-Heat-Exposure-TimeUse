"""
03_tables_and_regressions.py
----------------------------
Estimates two core empirical pillars on India's TUS 2024 x SHRUG District
Climate panel (~330,000+ working-age adults across ~620+ districts):

  Pillar 1 (Seasonal Heat DiD with District FE + Sub-Round FE):
    Y_idt = beta * (Summer_Q2_t x HighHeatDist_d) + X_idt' gamma
            + alpha_d (District FE) + lambda_t (Sub-Round & Day-of-Week FE) + eps_idt

  Pillar 2 (Clean Cooking Fuel & Women's Time Allocation, Within-District FE):
    Y_idt = beta * CleanCooking_h + X_idt' gamma (incl. log MPCE, appliances,
            HH size, social group, education) + alpha_d + lambda_t + eps_idt

Uses exact Frisch-Waugh-Lovell weighted within-district demeaning and
Stata reghdfe / fixest-equivalent district-clustered standard errors.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
TABLES = ROOT / "output" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)


def wmean(x, w):
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    return float(np.average(x[m], weights=w[m])) if m.any() else np.nan


def wls_fe_cluster(df, y_col, x_cols, absorb_col="pc11_district_id",
                   extra_fe_cols=None, weight_col="weight"):
    """
    Exact WLS absorbing 1-way high-dimensional Fixed Effects (absorb_col) via
    Frisch-Waugh-Lovell weighted demeaning, with extra low-dimensional FEs
    (Sub-Round, Day-of-Week) included explicitly and SEs clustered by absorb_col.
    Matches Stata `reghdfe` and R `fixest::feols` to machine precision.
    """
    extra_fe_cols = extra_fe_cols or []
    use_cols = list(dict.fromkeys([y_col] + x_cols + extra_fe_cols + [absorb_col] + ([weight_col] if weight_col else [])))
    sub = df[use_cols].dropna().copy()

    # Drop singleton districts (cannot identify within-district FE)
    g_counts = sub.groupby(absorb_col)[y_col].transform("size")
    sub = sub[g_counts >= 2].copy()

    y = sub[y_col].to_numpy(dtype=float)
    w = sub[weight_col].to_numpy(dtype=float) if weight_col else np.ones(len(sub), dtype=float)
    w = w / np.mean(w)

    X_parts = [sub[x_cols].astype(float)]
    for fc in extra_fe_cols:
        X_parts.append(pd.get_dummies(sub[fc].astype(str), prefix=fc, drop_first=True, dtype=float))
    X_df = pd.concat(X_parts, axis=1)
    col_names = list(X_df.columns)
    X = X_df.to_numpy(dtype=float)

    # Group indices for absorbed FE & clustering
    groups, g_idx = np.unique(sub[absorb_col].to_numpy(), return_inverse=True)
    G = len(groups)
    N = len(sub)

    # Compute weighted group means via np.add.at
    w_sum = np.zeros(G, dtype=float)
    np.add.at(w_sum, g_idx, w)

    wy_sum = np.zeros(G, dtype=float)
    np.add.at(wy_sum, g_idx, w * y)
    y_tilde = y - (wy_sum / w_sum)[g_idx]

    wX_sum = np.zeros((G, X.shape[1]), dtype=float)
    np.add.at(wX_sum, g_idx, w[:, None] * X)
    X_tilde = X - (wX_sum / w_sum[:, None])[g_idx]

    # Drop any variable collinear with absorbed FE (within-variance ~ 0)
    keep = np.std(X_tilde, axis=0) > 1e-10
    X_tilde = X_tilde[:, keep]
    col_names = [c for c, k in zip(col_names, keep) if k]
    K = X_tilde.shape[1]

    # Weighted least squares on demeaned arrays
    sw = np.sqrt(w)
    Xw = X_tilde * sw[:, None]
    yw = y_tilde * sw
    beta, _, rank, _ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = y_tilde - X_tilde @ beta

    # Within-R^2 and Overall-R^2
    tss_within = np.sum(w * y_tilde ** 2)
    rss = np.sum(w * resid ** 2)
    r2_within = 1.0 - rss / tss_within if tss_within > 0 else np.nan
    y_bar = np.average(y, weights=w)
    r2_full = 1.0 - rss / np.sum(w * (y - y_bar) ** 2)

    # Cluster-robust variance matrix (clustered by absorb_col)
    XtWX_inv = np.linalg.pinv(Xw.T @ Xw)
    S = np.zeros((G, K), dtype=float)
    np.add.at(S, g_idx, (w * resid)[:, None] * X_tilde)
    meat = S.T @ S

    dof_adj = (G / (G - 1.0)) * ((N - 1.0) / max(N - G - rank, 1))
    V = dof_adj * (XtWX_inv @ meat @ XtWX_inv)
    se = np.sqrt(np.maximum(np.diag(V), 0.0))

    params = {}
    for i, nm in enumerate(col_names):
        if nm in x_cols:
            t_st = beta[i] / se[i] if se[i] > 0 else np.nan
            pv = float(2.0 * stats.t.sf(abs(t_st), df=max(G - 1, 1))) if np.isfinite(t_st) else np.nan
            params[nm] = {"beta": float(beta[i]), "se": float(se[i]), "t": float(t_st), "p": pv}

    return {
        "params": params,
        "N": int(N),
        "G": int(G),
        "R2_within": float(r2_within),
        "R2_full": float(r2_full),
    }


def make_table1(df):
    groups = [
        ("All Adults (15-64)", df),
        ("Female (15-64)", df[df["female"] == 1]),
        ("Male (15-64)", df[df["female"] == 0]),
        ("Rural Adults", df[df["urban"] == 0]),
        ("Urban Adults", df[df["urban"] == 1]),
        ("High-Heat Districts (>=42 C)", df[df["high_heat_dist"] == 1]),
        ("Moderate/Cool Districts (<42 C)", df[df["high_heat_dist"] == 0]),
        ("Women: Clean Cooking (LPG/Gas/Elec)", df[(df["female"] == 1) & (df["clean_cooking"] == 1)]),
        ("Women: Biomass / Solid Fuel", df[(df["female"] == 1) & (df["clean_cooking"] == 0)]),
    ]
    rows = []
    for label, sub in groups:
        w = sub["weight"].to_numpy()
        rows.append({
            "Group": label,
            "Unweighted_N": len(sub),
            "Weighted_Pop_Millions": round(w.sum() / 1e6, 2),
            "Paid_Work_Min": round(wmean(sub["paid_work_min"].to_numpy(), w), 1),
            "Outdoor_Paid_Min": round(wmean(sub["outdoor_paid_min"].to_numpy(), w), 1),
            "OwnUse_Goods_Min": round(wmean(sub["ownuse_goods_min"].to_numpy(), w), 1),
            "Fuel_Water_Min": round(wmean(sub["fuel_water_min"].to_numpy(), w), 1),
            "Cooking_Min": round(wmean(sub["cooking_min"].to_numpy(), w), 1),
            "Domestic_Unpaid_Min": round(wmean(sub["domestic_unpaid_min"].to_numpy(), w), 1),
            "Care_Unpaid_Min": round(wmean(sub["care_unpaid_min"].to_numpy(), w), 1),
            "Leisure_Min": round(wmean(sub["leisure_min"].to_numpy(), w), 1),
            "Sleep_Rest_Min": round(wmean(sub["sleep_rest_min"].to_numpy(), w), 1),
            "Clean_Cooking_Pct": round(100 * wmean(sub["clean_cooking"].to_numpy(), w), 1),
        })
    t1 = pd.DataFrame(rows)
    t1.to_csv(TABLES / "table1_summary_stats.csv", index=False)
    print("\n=== TABLE 1: Weighted Daily Time Allocation (Minutes / Day, TUS 2024) ===")
    print(t1[["Group", "Unweighted_N", "Paid_Work_Min", "Outdoor_Paid_Min",
              "Cooking_Min", "Domestic_Unpaid_Min", "Fuel_Water_Min", "Clean_Cooking_Pct"]].to_string(index=False))
    return t1


def make_pillar1_heat_did(df):
    # Restrict to matched SHRUG climate districts & normal-day diaries (robustness includes all days)
    base = df[df["pc11_district_id"].notna() & (df["normal_day"] == 1)].copy()
    base["age_sq"] = base["Age"] ** 2
    base["summer_x_heat"] = base["summer_q2"] * base["high_heat_dist"]
    base["summer_x_ztemp"] = base["summer_q2"] * base["z_max_temp"]
    base["is_st"] = (base["Social_Group"].astype(str).str.strip() == "1").astype(float)
    base["is_sc"] = (base["Social_Group"].astype(str).str.strip() == "2").astype(float)
    base["is_obc"] = (base["Social_Group"].astype(str).str.strip() == "3").astype(float)

    controls = ["Age", "age_sq", "female", "urban", "married", "graduate_plus",
                "log_mpce", "Household_Size", "is_st", "is_sc", "is_obc"]
    controls_nofem = [c for c in controls if c != "female"]
    fe_extra = ["sub_round", "Day_of_Week"]

    emp = base[base["is_employed"] == 1]
    agri = base[base["is_agri_worker"] == 1]
    women = base[base["female"] == 1]
    men_emp = emp[emp["female"] == 0]
    women_emp = emp[emp["female"] == 1]

    specs = [
        ("DiD (Binary >=42 C)", "Outdoor Paid Work (All Employed)", emp, "outdoor_paid_min", ["summer_x_heat"] + controls, "summer_x_heat"),
        ("DiD (Binary >=42 C)", "Outdoor Paid Work (Agricultural Workers)", agri, "outdoor_paid_min", ["summer_x_heat"] + controls, "summer_x_heat"),
        ("DiD (Binary >=42 C)", "Outdoor Paid Work (Male Employed)", men_emp, "outdoor_paid_min", ["summer_x_heat"] + controls_nofem, "summer_x_heat"),
        ("DiD (Binary >=42 C)", "Outdoor Paid Work (Female Employed)", women_emp, "outdoor_paid_min", ["summer_x_heat"] + controls_nofem, "summer_x_heat"),
        ("DiD (Binary >=42 C)", "Total Outdoor Time (All Adults)", base, "total_outdoor_min", ["summer_x_heat"] + controls, "summer_x_heat"),
        ("DiD (Binary >=42 C)", "Unpaid Domestic + Care (Women)", women, "unpaid_total_min", ["summer_x_heat"] + controls_nofem, "summer_x_heat"),
        ("DiD (Binary >=42 C)", "Sleep & Rest Time (All Adults)", base, "sleep_rest_min", ["summer_x_heat"] + controls, "summer_x_heat"),
        ("Continuous (+1 SD Temp)", "Outdoor Paid Work (All Employed)", emp, "outdoor_paid_min", ["summer_x_ztemp"] + controls, "summer_x_ztemp"),
        ("Continuous (+1 SD Temp)", "Outdoor Paid Work (Agricultural Workers)", agri, "outdoor_paid_min", ["summer_x_ztemp"] + controls, "summer_x_ztemp"),
        ("Continuous (+1 SD Temp)", "Total Outdoor Time (All Adults)", base, "total_outdoor_min", ["summer_x_ztemp"] + controls, "summer_x_ztemp"),
        ("Continuous (+1 SD Temp)", "Sleep & Rest Time (All Adults)", base, "sleep_rest_min", ["summer_x_ztemp"] + controls, "summer_x_ztemp"),
    ]

    rows = []
    for panel, label, sub, ycol, xcols, key in specs:
        res = wls_fe_cluster(sub, ycol, xcols, absorb_col="pc11_district_id", extra_fe_cols=fe_extra)
        p = res["params"][key]
        rows.append({
            "Panel": panel,
            "Outcome_and_Sample": label,
            "Beta_Minutes": round(p["beta"], 2),
            "SE_Clustered": round(p["se"], 2),
            "CI95_Low": round(p["beta"] - 1.96 * p["se"], 2),
            "CI95_High": round(p["beta"] + 1.96 * p["se"], 2),
            "P_Value": round(p["p"], 5),
            "R2_Full": round(res["R2_full"], 4),
            "N": res["N"],
            "District_Clusters": res["G"],
        })
    t2 = pd.DataFrame(rows)
    t2.to_csv(TABLES / "table2_heat_did_regressions.csv", index=False)
    print("\n=== TABLE 2 (PILLAR 1): Seasonal Heat DiD (District FE + Sub-Round FE, District-Clustered SEs) ===")
    print(t2[["Panel", "Outcome_and_Sample", "Beta_Minutes", "SE_Clustered", "P_Value", "N", "District_Clusters"]].to_string(index=False))
    return t2


def make_pillar2_clean_cooking(df):
    women = df[(df["female"] == 1) & df["pc11_district_id"].notna() & df["clean_cooking"].notna() & (df["normal_day"] == 1)].copy()
    women["age_sq"] = women["Age"] ** 2
    women["is_st"] = (women["Social_Group"].astype(str).str.strip() == "1").astype(float)
    women["is_sc"] = (women["Social_Group"].astype(str).str.strip() == "2").astype(float)
    women["is_obc"] = (women["Social_Group"].astype(str).str.strip() == "3").astype(float)
    women["dom_plus_ownuse_min"] = women["domestic_unpaid_min"] + women["ownuse_goods_min"]

    controls = ["clean_cooking", "Age", "age_sq", "urban", "married", "graduate_plus",
                "log_mpce", "Household_Size", "mech_washing", "is_st", "is_sc", "is_obc"]
    controls_rural = [c for c in controls if c != "urban"]
    fe_extra = ["sub_round", "Day_of_Week"]

    rural_w = women[women["urban"] == 0]
    urban_w = women[women["urban"] == 1]

    specs = [
        ("All Women (15-64)", "Cooking & Food Prep (ICATUS 31x)", women, "cooking_min", controls),
        ("All Women (15-64)", "Firewood & Water Collection (241-249)", women, "fuel_water_min", controls),
        ("All Women (15-64)", "Own-Use Production Goods (2xx)", women, "ownuse_goods_min", controls),
        ("All Women (15-64)", "Total Unpaid Domestic + Own-Use", women, "dom_plus_ownuse_min", controls),
        ("All Women (15-64)", "Paid Employment (1xx)", women, "paid_work_min", controls),
        ("All Women (15-64)", "Leisure & Mass Media (8xx)", women, "leisure_min", controls),
        ("All Women (15-64)", "Sleep & Rest (91x)", women, "sleep_rest_min", controls),
        ("Rural Women (15-64)", "Cooking & Food Prep (ICATUS 31x)", rural_w, "cooking_min", controls_rural),
        ("Rural Women (15-64)", "Firewood & Water Collection (241-249)", rural_w, "fuel_water_min", controls_rural),
        ("Rural Women (15-64)", "Total Unpaid Domestic + Own-Use", rural_w, "dom_plus_ownuse_min", controls_rural),
        ("Rural Women (15-64)", "Leisure & Mass Media (8xx)", rural_w, "leisure_min", controls_rural),
        ("Urban Women (15-64)", "Cooking & Food Prep (ICATUS 31x)", urban_w, "cooking_min", controls_rural),
        ("Urban Women (15-64)", "Total Unpaid Domestic + Own-Use", urban_w, "dom_plus_ownuse_min", controls_rural),
    ]

    rows = []
    for sample_lbl, out_lbl, sub, ycol, xcols in specs:
        res = wls_fe_cluster(sub, ycol, xcols, absorb_col="pc11_district_id", extra_fe_cols=fe_extra)
        p = res["params"]["clean_cooking"]
        rows.append({
            "Sample": sample_lbl,
            "Outcome": out_lbl,
            "Beta_CleanCooking_Min": round(p["beta"], 2),
            "SE_Clustered": round(p["se"], 2),
            "CI95_Low": round(p["beta"] - 1.96 * p["se"], 2),
            "CI95_High": round(p["beta"] + 1.96 * p["se"], 2),
            "P_Value": round(p["p"], 6),
            "R2_Full": round(res["R2_full"], 4),
            "N": res["N"],
            "District_Clusters": res["G"],
        })
    t3 = pd.DataFrame(rows)
    t3.to_csv(TABLES / "table3_clean_cooking_regressions.csv", index=False)
    print("\n=== TABLE 3 (PILLAR 2): Clean Cooking Fuel & Women's Daily Time Use (Within-District FE) ===")
    print(t3[["Sample", "Outcome", "Beta_CleanCooking_Min", "SE_Clustered", "P_Value", "N"]].to_string(index=False))
    return t3


def make_district_map_panel(df):
    sub = df[df["pc11_district_id"].notna()].copy()
    sub["pc11_district_id"] = sub["pc11_district_id"].astype(int)
    rows = []
    for did, g in sub.groupby("pc11_district_id"):
        w = g["weight"].to_numpy()
        gw = g[g["female"] == 1]
        ge = g[g["is_employed"] == 1]
        ge_sum = ge[ge["summer_q2"] == 1]
        ge_non = ge[ge["summer_q2"] == 0]
        rows.append({
            "pc11_district_id": did,
            "d_name": g["d_name"].iloc[0],
            "max_temp_c": round(float(g["max_temp_c"].iloc[0]), 2),
            "high_heat_dist": int(g["high_heat_dist"].iloc[0]),
            "n_adults": len(g),
            "clean_cooking_pct": round(100 * wmean(g["clean_cooking"].to_numpy(), w), 2),
            "female_unpaid_min": round(wmean(gw["unpaid_total_min"].to_numpy(), gw["weight"].to_numpy()), 1) if len(gw) else np.nan,
            "female_cooking_min": round(wmean(gw["cooking_min"].to_numpy(), gw["weight"].to_numpy()), 1) if len(gw) else np.nan,
            "summer_out_paid_shift": round(
                wmean(ge_sum["outdoor_paid_min"].to_numpy(), ge_sum["weight"].to_numpy()) -
                wmean(ge_non["outdoor_paid_min"].to_numpy(), ge_non["weight"].to_numpy()), 1
            ) if (len(ge_sum) >= 15 and len(ge_non) >= 15) else np.nan,
        })
    t4 = pd.DataFrame(rows)
    t4.to_csv(TABLES / "table4_district_map_panel.csv", index=False)
    print(f"\nSaved district spatial panel -> {TABLES / 'table4_district_map_panel.csv'} ({len(t4)} districts)")
    return t4


def main():
    print("Loading clean TUS 2024 x SHRUG adult panel...")
    df = pd.read_csv(CLEAN / "tus2024_climate_adults.csv", low_memory=False)
    print(f"Loaded {len(df):,} working-age person-days across {df['pc11_district_id'].nunique()} matched SHRUG districts.")
    make_table1(df)
    make_pillar1_heat_did(df)
    make_pillar2_clean_cooking(df)
    make_district_map_panel(df)


if __name__ == "__main__":
    main()
