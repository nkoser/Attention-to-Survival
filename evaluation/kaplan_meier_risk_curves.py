import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from lifelines.plotting import add_at_risk_counts

# optional (für Fisher-p)
try:
    from scipy.stats import fisher_exact
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


def limit(df, event_col, time_col, time_horizon):
    df = df.copy()
    true_event = df[event_col]
    true_time = df[time_col]
    dummy_event = true_event.copy()
    dummy_event[true_time > time_horizon] = 0
    df[event_col] = dummy_event
    df[time_col] = np.minimum(true_time, time_horizon)
    return df


def main():
    astf_path = 'results/predictions.csv'
    cox_path = 'results/cox_predictions.csv'

    time_col = "V1HIPF"
    event_col = "V1HIPI"
    t0 = 1825  # Horizon (Days)

    df_astf = pd.read_csv(astf_path)
    df_cox = pd.read_csv(cox_path)

    df_test = df_astf.merge(df_cox, on='ID', how='left')
    test_df = limit(df_test, event_col, time_col, time_horizon=t0)

    models = {
        "ATSF MM LR": "pred_1825",
        "CoxPH BMD": "log_partial_hazard",
    }

    def km_by_quartile_test(df_test, score_col, name, time_col="V1HIPF", event_col="V1HIPI", t0=3650):
        df = df_test.dropna(subset=[time_col, event_col, score_col]).copy()
        df[event_col] = df[event_col].astype(int)

        labels = ["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]
        qcol = f"quartile_{name}"

        # Quartile (robust bei vielen Ties)
        df[qcol] = pd.qcut(df[score_col].rank(method="first"), q=4, labels=labels)

        # ----------------------------
        # KM plot nach Quartilen (und KM-Modelle speichern)
        # ----------------------------
        km_models = {}
        plt.figure(figsize=(10, 7))
        ax = None

        for lab in labels:
            sub = df[df[qcol] == lab]

            km = KaplanMeierFitter()
            km.fit(sub[time_col], event_observed=sub[event_col], label=lab)
            km_models[lab] = km

            ax = km.plot_survival_function(ci_show=True, show_censors=True)

        ax.set_xlim(0, t0)
        ax.set_xticks(np.linspace(0, t0, 5))
        ax.set_ylim(0.9, 1.0)
        ax.grid(True, which="both", color="#d3d3d3", linestyle="-", linewidth=0.8, alpha=0.6)
        plt.xlabel("Time [days]", fontsize=14)
        plt.ylabel("S(t)", fontsize=14)
        ax.tick_params(axis="both", labelsize=12)
        ax.legend(fontsize=12)
        
        plt.tight_layout()
        #add_at_risk_counts(*[km_models[lab] for lab in labels], ax=ax)
        plt.savefig(f"time_{t0}_km_{name.replace(' ', '_')}.svg")
        plt.show()

        # ----------------------------
        # KM-basiertes Risiko am Horizont: 1 - S(t0)
        # ----------------------------
        S_at_t0 = {lab: float(km_models[lab].predict(t0)) for lab in labels}
        risk_at_t0 = {lab: 1.0 - S for lab, S in S_at_t0.items()}

        print(f"\n{name} – KM Risiko am Horizont t={t0}: 1 - S(t)")
        for lab in labels:
            print(f"  {lab}: S({t0})={S_at_t0[lab]:.4f}  ->  Risk={risk_at_t0[lab]:.4f}")

        q1_label = "Q1 (lowest)"
        q4_label = "Q4 (highest)"
        if q1_label in risk_at_t0 and q4_label in risk_at_t0:
            r1_km = risk_at_t0[q1_label]
            r4_km = risk_at_t0[q4_label]
            rd_km = r4_km - r1_km
            rr_km = (r4_km / r1_km) if r1_km > 0 else np.inf
 
            print(f"\n{name} – KM Vergleich Q4 vs Q1 am Horizont t={t0}:")
            print(f"  Risk_Q1 = {r1_km:.4f}, Risk_Q4 = {r4_km:.4f}")
            print(f"  RD_KM (Q4-Q1) = {rd_km:.4f}")
            print(f"  RR_KM (Q4/Q1) = {rr_km:.3f}")

        # ----------------------------
        # Log-rank über 4 Gruppen
        # ----------------------------
        lr = multivariate_logrank_test(df[time_col], df[qcol], df[event_col]).summary
        print(f"\n{name} – Log-rank (4 Gruppen):")
        print(lr)

        # ----------------------------
        # Eventrate je Quartil + Fraktur/No-Fraktur Ratio ("Odds")
        # ----------------------------
        tab = df.groupby(qcol)[event_col].agg(n="count", events="sum").copy()
        tab["non_events"] = tab["n"] - tab["events"]
        tab["event_rate"] = tab["events"] / tab["n"]
        tab["fractured_vs_not_ratio"] = tab["events"] / tab["non_events"].replace(0, np.nan)

        print(f"\n{name} – Events je Quartil:")
        print(tab)

        # ----------------------------
        # Vergleich Q4 vs Q1 als RD / RR / OR (+ Fisher-p optional)
        # ----------------------------
        if q1_label in tab.index and q4_label in tab.index:
            e1 = int(tab.loc[q1_label, "events"])
            n1 = int(tab.loc[q1_label, "n"])
            ne1 = int(tab.loc[q1_label, "non_events"])

            e4 = int(tab.loc[q4_label, "events"])
            n4 = int(tab.loc[q4_label, "n"])
            ne4 = int(tab.loc[q4_label, "non_events"])

            r1 = e1 / n1
            r4 = e4 / n4
            rd = r4 - r1  # Risk difference

            # RD CI (Wald) für Differenz zweier Anteile
            se_rd = np.sqrt((r1 * (1 - r1)) / n1 + (r4 * (1 - r4)) / n4)
            rd_lo, rd_hi = rd - 1.96 * se_rd, rd + 1.96 * se_rd

            # Kontinuitätskorrektur bei 0-Zellen
            cc = 0.5
            e1c, ne1c = (e1 + cc, ne1 + cc) if (e1 == 0 or ne1 == 0) else (e1, ne1)
            e4c, ne4c = (e4 + cc, ne4 + cc) if (e4 == 0 or ne4 == 0) else (e4, ne4)

            # OR + 95% CI (log-OR)
            or_ = (e4c / ne4c) / (e1c / ne1c)
            se_log_or = np.sqrt(1/e4c + 1/ne4c + 1/e1c + 1/ne1c)
            or_lo = np.exp(np.log(or_) - 1.96 * se_log_or)
            or_hi = np.exp(np.log(or_) + 1.96 * se_log_or)

            # RR + 95% CI (log-RR)
            rr = (e4c / (e4c + ne4c)) / (e1c / (e1c + ne1c))
            se_log_rr = np.sqrt((1/e4c) - (1/(e4c + ne4c)) + (1/e1c) - (1/(e1c + ne1c)))
            rr_lo = np.exp(np.log(rr) - 1.96 * se_log_rr)
            rr_hi = np.exp(np.log(rr) + 1.96 * se_log_rr)

            print(f"\n{name} – Q4 vs Q1 (binär @Horizont):")
            print(f"  Risiko Q1 = {r1:.3%} | Risiko Q4 = {r4:.3%}")
            print(f"  RD(Q4-Q1) = {rd:.3%} (95% CI {rd_lo:.3%}–{rd_hi:.3%})")
            print(f"  RR(Q4/Q1) = {rr:.3f} (95% CI {rr_lo:.3f}–{rr_hi:.3f})")
            print(f"  OR(Q4/Q1) = {or_:.3f} (95% CI {or_lo:.3f}–{or_hi:.3f})")

            if _HAS_SCIPY:
                _, p_fisher = fisher_exact([[e4, ne4], [e1, ne1]], alternative="two-sided")
                print(f"  Fisher exact p = {p_fisher:.3g}")
            else:
                print("  (SciPy nicht verfügbar → Fisher-p nicht berechnet)")

        else:
            print(f"\n{name} – Q1 oder Q4 fehlt, kein Q4-vs-Q1 Vergleich möglich.")

        # ----------------------------
        # HR(Q4 vs Q1) via Cox auf Quartil (nur Q1/Q4)
        # ----------------------------
        df_14 = df[df[qcol].isin([q1_label, q4_label])].copy()
        df_14 = df_14.dropna(subset=[qcol, time_col, event_col])

        if df_14[qcol].nunique() == 2 and len(df_14) > 0:
            df_14[qcol] = pd.Categorical(df_14[qcol], categories=[q1_label, q4_label], ordered=True)
            df_14_dum = pd.get_dummies(df_14, columns=[qcol], drop_first=True)

            dummy_cols = [c for c in df_14_dum.columns if c.startswith(qcol + "_")]
            if len(dummy_cols) == 1:
                dummy = dummy_cols[0]
                cph = CoxPHFitter()
                cph.fit(df_14_dum[[time_col, event_col, dummy]],
                        duration_col=time_col, event_col=event_col)

                hr = cph.summary.loc[dummy, "exp(coef)"]
                lo = cph.summary.loc[dummy, "exp(coef) lower 95%"]
                hi = cph.summary.loc[dummy, "exp(coef) upper 95%"]
                p  = cph.summary.loc[dummy, "p"]

                print(f"\n{name} – HR (Q4 vs Q1): {hr:.3f} (95% CI {lo:.3f}–{hi:.3f}), p={p:.3g}")
            else:
                print(f"\n{name} – HR(Q4 vs Q1): Dummy-Spalte nicht eindeutig: {dummy_cols}")
        else:
            print(f"\n{name} – HR(Q4 vs Q1): nicht berechenbar (eine Gruppe fehlt oder zu wenig Daten).")

    for name, col in models.items():
        km_by_quartile_test(test_df, col, name, time_col=time_col, event_col=event_col, t0=t0)


if __name__ == "__main__":
    main()
