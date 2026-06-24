import pandas as pd
from pathlib import Path
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.metrics import roc_auc_score

from models.dctm import c_index_t


class CoxModelRunner:
    def __init__(self, train_csv_path,
                 test_scv_path,
                 data_columns,
                 event_columns,
                 impute_non_numeric=False,
                 seed=42,
                 categorical_columns=None,
                 continuous_columns=None):

        self.continuous_columns = continuous_columns
        self.categorical_columns = categorical_columns
        self.impute_non_numeric = impute_non_numeric
        self.test_scv_path = test_scv_path
        self.train_csv_path = train_csv_path
        self.data_columns = data_columns
        self.event_columns = event_columns  # [duration_col, event_col]
        self.seed = seed
        self.df_train = None
        self.cph = None

    def load_data(self, csv_path: str | pd.DataFrame = None):
        if isinstance(self.data_columns, str):
            df = pd.read_csv(csv_path)
        else:
            df = csv_path
        df = df[
            pd.to_numeric(df['V1HIPI'], errors='coerce').notnull()
            & pd.to_numeric(df['V1HIPF'], errors='coerce').notnull()
            ]
        df = df.drop_duplicates(subset='ID', keep='first')
        return df


    def predict_survival_at_time(
            self,
            df_cox: pd.DataFrame,
            time_point: float = 3650,
            add_to_df: bool = False,
            colname: str | None = None,
    ) -> pd.Series:
        """
        Gibt für jede Zeile in df_cox die vorhergesagte Überlebenswahrscheinlichkeit S(time_point) zurück.
        Optional: schreibt die Werte als neue Spalte in df_cox.
        """
        if self.cph is None:
            raise RuntimeError("Model ist nicht gefittet. Erst fit(...) oder run(...) ausführen.")

        # Nur Kovariaten an lifelines übergeben (keine duration/event Spalten)
        X = df_cox[self.data_columns]

        # Ergebnis: DataFrame mit Index = [time_point], Columns = Individuals (df_cox Index)
        sf = self.cph.predict_survival_function(X, times=[time_point])

        # Erste (und einzige) Zeile => Series: index entspricht df_cox.index
        surv = sf.iloc[0]
        surv.index = df_cox.index  # zur Sicherheit alignen

        name = colname or f"survival_{int(time_point)}"
        surv.name = name

        if add_to_df:
            df_cox[name] = surv.values

        return surv

    def _prepare_cox_df(self, subset_df):
        target_cols = self.data_columns + self.event_columns
        # Convert target columns to numeric (invalid -> NaN)
        numeric = subset_df[target_cols].apply(pd.to_numeric, errors='coerce')
        # Optional: impute non-numeric values in data_columns with the column mean
        if getattr(self, 'impute_non_numeric', False):

            if self.categorical_columns is not None:
                for col in self.categorical_columns:
                    if col in numeric.columns:
                        numeric[col] = numeric[col].fillna(0)
            if self.continuous_columns is not None:
                for col in self.continuous_columns:
                    if col in numeric.columns:
                        mean_val = numeric[col].mean(skipna=True)
                        if pd.notnull(mean_val):
                            numeric[col] = numeric[col].fillna(mean_val)
            if self.categorical_columns is None and self.continuous_columns is None:
                for col in self.data_columns:
                    if col in numeric.columns:
                        mean_val = numeric[col].mean(skipna=True)
                        if pd.notnull(mean_val):
                            numeric[col] = numeric[col].fillna(mean_val)

        # Replace the original columns with the numeric versions
        num_df = subset_df.drop(target_cols, axis=1).join(numeric)
        num_df = num_df[num_df[self.data_columns + self.event_columns].notnull().all(axis=1)]
        df_cox = num_df[['ID'] + self.event_columns + self.data_columns]
        return df_cox

    # def _prepare_cox_df(self, subset_df):
    #    num_df = subset_df.drop(self.data_columns + self.event_columns, axis=1).join(
    #        subset_df[self.data_columns + self.event_columns].apply(pd.to_numeric, errors='coerce')
    #    )
    #    num_df = num_df[num_df[self.data_columns + self.event_columns].notnull().all(axis=1)]
    #    df_cox = num_df[['ID'] + self.event_columns + self.data_columns]
    #    return df_cox

    def fit(self, df_cox):
        self.cph = CoxPHFitter()
        self.cph.fit(df_cox, duration_col=self.event_columns[0], event_col=self.event_columns[1])
        return self.cph

    def validate(self, df_cox, time_horizon=3650):
        y = self.cph.predict_log_partial_hazard(df_cox)
        c_index = c_index_t(y, df_cox[self.event_columns[0]], df_cox[self.event_columns[1]], time_horizon=time_horizon)
        auc = roc_auc_score(df_cox[self.event_columns[1]], y)

        # print(concordance_index(df_cox[self.event_columns[0]], -df_cox['V1OSTW'], df_cox[self.event_columns[1]]))
        return c_index, auc

    def fit_model_and_get_log_partial_hazards(self) -> pd.Series:
        df_train = self.load_data(self.train_csv_path)
        df_train = df_train[df_train['use'] == 'train']
        df_test = self.load_data(self.test_scv_path)

        train_cox = self._prepare_cox_df(df_train)
        self.fit(train_cox[self.event_columns + self.data_columns])

        test_cox = self._prepare_cox_df(df_test)
        partial_hazard = self.cph.predict_log_partial_hazard(test_cox[self.event_columns + self.data_columns])
        for col in [1825,3650]:
            survival_function = self.predict_survival_at_time(test_cox[self.event_columns + self.data_columns], time_point=col)
            test_cox[f'survival_{col}'] = survival_function.values
        test_cox['log_partial_hazard'] = partial_hazard
        return test_cox

    def run(self):
        df_train = self.load_data(self.train_csv_path)
        df_train = df_train[df_train['use'] == 'train']
        df_test = self.load_data(self.test_scv_path)

        train_cox = self._prepare_cox_df(df_train[['ID'] + self.event_columns + self.data_columns])
        self.fit(train_cox[self.event_columns + self.data_columns])

        val_cox = self._prepare_cox_df(df_test[['ID'] + self.event_columns + self.data_columns])

        c_index, auc = self.validate(val_cox, time_horizon=8000)
        print(f"Concordance index: {c_index:.4f}")
        return c_index, auc


if __name__ == "__main__":
    data_dir = Path("data")
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    cox_models = {
        'FRAX_V_WO': ['AGE', 'BMI', 'DRINK3', 'SMOKE', 'STEVER', 'RA', 'PARENTHIP', 'FRACTURE'],
        'FRAX_V_W': ['AGE', 'BMI', 'DRINK3', 'SMOKE', 'STEVER', 'RA', 'PARENTHIP', 'FRACTURE', 'V2FND'],
        'FRAX_HIPW': ['V1HIPW'],
        'FRAX_HIPWO': ['V1HIPWO'],
    }

    # data_columns = ['V1OSTW']  # 'AGE','BMI', 'DRINK3', 'SMOKE', 'STEVER', 'RA', 'PARENTHIP', 'FRACTURE']  # 'V1WGHT', 'V1HTCM25', 'V1DRINK', 'V1SMOKE', 'V1HIP50_y', 'V1PFX', 'V2FND']
    event_columns = ['V1HIPF', 'V1HIPI']

    names = []
    c_indices = []
    aucs = []

    for model_name, data_columns in cox_models.items():
        print(f"Running Cox Model: {model_name} with columns: {data_columns}")

        df_1 = pd.read_csv(data_dir / 'dataset_dataframe_train_val_stratified.csv')

        df_train = df_1[df_1['use'] == 'train']
        df_test = pd.read_csv(data_dir / 'test_dataset_merged_stratified.csv')
        # df_test = df_1[df_1['use'] == 'val']
        # df_test.dropna(subset='Path', inplace=True)
        # df_test = df_1[df_1['use'] == 'test']

        cox_runner = CoxModelRunner(df_train, df_test, data_columns, event_columns)
        c_index, auc = cox_runner.run()

        names.append(model_name)
        c_indices.append(c_index)
        aucs.append(auc)

    pd.DataFrame({
        'Names': names,
        'C_Index': c_indices,
        'AUC': aucs
    }).to_csv(results_dir / 'cox_model_results.csv', index=False)

    # C Index FRAX

    df_1 = pd.read_csv(data_dir / 'dataset_dataframe_train_val_projection_stratified.csv')
    df_train = df_1[df_1['use'] == 'train']
    df_test = pd.read_csv(data_dir / 'test_dataset_cleaned_stratified.csv')
    data_columns = ['V1HIPW', 'V1HIPWO']
    df_test.dropna(subset='Path', inplace=True)
    cox_runner = CoxModelRunner(df_train, df_test, data_columns, event_columns)

    df_train = cox_runner.load_data(df_train)
    df_train = df_train[df_train['use'] == 'train']
    df_test = cox_runner.load_data(df_train)

    train_cox = cox_runner._prepare_cox_df(df_train)
    test_cox = cox_runner._prepare_cox_df(df_test)

    print('C Index: FRAX_HIPW',
          concordance_index(test_cox[event_columns[0]], -test_cox['V1HIPW'], test_cox[event_columns[1]]))
    print('C Index: FRAX_HIPWO',
          concordance_index(test_cox[event_columns[0]], -test_cox['V1HIPWO'], test_cox[event_columns[1]]))

    auc_v1hipw = roc_auc_score(test_cox[event_columns[1]].values, test_cox['V1HIPW'].values)
    auc_v1hipwo = roc_auc_score(test_cox[event_columns[1]].values, test_cox['V1HIPWO'].values)

    print('AUC: FRAX_HIPW', auc_v1hipw)
    print('AUC: FRAX_HIPWO', auc_v1hipwo)

    df_frax_results = pd.DataFrame({
        'Names': ['FRAX_HIPW', 'FRAX_HIPWO'],
        'C_Index': [
            concordance_index(test_cox[event_columns[0]], -test_cox['V1HIPW'], test_cox[event_columns[1]]),
            concordance_index(test_cox[event_columns[0]], -test_cox['V1HIPWO'], test_cox[event_columns[1]])
        ],
        'AUC': [auc_v1hipw, auc_v1hipwo]
    })

    df_frax_results.to_csv(results_dir / 'FRAX_results.csv', index=False)
