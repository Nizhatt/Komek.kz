# Same preprocessing as the notebook. Used by train_model.py and app.py.
import numpy as np
import pandas as pd

YES_NO = ["schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]
CAT_COLS = ["school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob", "reason", "guardian"]
NUM_COLS = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures",
            "famrel", "freetime", "goout", "health", "total_alc", "log_absences"]


def prepare(raw: pd.DataFrame, columns=None) -> pd.DataFrame:
    df = raw.copy()
    df["total_alc"] = df["Dalc"] + df["Walc"]
    df["log_absences"] = np.log1p(df["absences"])
    df = df.drop(columns=["Dalc", "Walc", "absences"])
    for col in YES_NO:
        df[col] = df[col].map({"yes": 1, "no": 0})
    if columns is None:            # training: drop_first like the notebook
        return pd.get_dummies(df, columns=CAT_COLS, drop_first=True, dtype=int)
    # one row from the app: make the same columns, missing dummies = 0
    df = pd.get_dummies(df, columns=CAT_COLS, dtype=int)
    return df.reindex(columns=columns, fill_value=0)
