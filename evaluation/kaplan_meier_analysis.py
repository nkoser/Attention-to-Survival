import pandas as pd
from lifelines import KaplanMeierFitter
import matplotlib.pyplot as plt
from lifelines.plotting import add_at_risk_counts


def prepare_df(df, cols):
    for col in cols:
        df[col].apply(pd.to_numeric, errors='coerce').fillna(0, inplace=True)
    return df


def select_columns(df, cols):
    d = df.copy()
    return d[cols]


def main():
    train_df = pd.read_csv('data/dataset_dataframe_train_val_stratified.csv')
    test_df = pd.read_csv('data/test_dataset_merged_stratified.csv')
    time_col = 'V1HIPF'
    event_col = 'V1HIPI'

    train_df = prepare_df(train_df, [time_col, event_col])
    test_df = prepare_df(test_df, [time_col, event_col])

    train_df = select_columns(train_df, ['ID', time_col, event_col])
    test_df = select_columns(test_df, ['ID', time_col, event_col])

    dataset = pd.concat([train_df, test_df], ignore_index=True)

    kmf = KaplanMeierFitter()

    n = len(dataset)
    events = dataset[event_col].sum()
    print("N:", n)
    print("Events:", events, f"({events / n:.1%})")
    print("Censored:", n - events, f"({(n - events) / n:.1%})")
    print("Max time:", dataset[time_col].max())
    print("Min time:", dataset[time_col].min())

    plt.figure()

    kmf.fit(dataset[time_col], event_observed=dataset[event_col], label="KM")
    kmf.plot_survival_function(ci_show=True, show_censors=True)
    #add_at_risk_counts(kmf, ax=ax)
    print("Median:", kmf.median_survival_time_)

    plt.xlabel("Time")
    plt.ylabel("S(t) = Event-free / Survival")
    plt.title("Kaplan-Meier Survival Curve")
    plt.show()


if __name__ == "__main__":
    main()
