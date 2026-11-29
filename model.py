"""Bagian machine learning: memuat data, melatih model, dan menghitung evaluasi."""
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

NAMA_SPESIES = ["Setosa", "Versicolor", "Virginica"]
LABEL_FITUR = {
    "sepal length (cm)": "Panjang sepal (cm)",
    "sepal width (cm)": "Lebar sepal (cm)",
    "petal length (cm)": "Panjang petal (cm)",
    "petal width (cm)": "Lebar petal (cm)",
}


def latih_model():
    data = load_iris(as_frame=True)
    X, y = data.data, data.target
    X_latih, X_uji, y_latih, y_uji = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_latih, y_latih)
    y_pred = model.predict(X_uji)

    laporan = pd.DataFrame(
        classification_report(
            y_uji, y_pred, target_names=NAMA_SPESIES, output_dict=True
        )
    ).T.round(3)

    return {
        "model": model,
        "fitur": list(X.columns),
        "statistik": X.describe().T,
        "rata_per_kelas": X.groupby(y).median(),
        "jumlah_latih": len(X_latih),
        "jumlah_uji": len(X_uji),
        "akurasi": accuracy_score(y_uji, y_pred),
        "laporan": laporan,
        "cm": confusion_matrix(y_uji, y_pred),
        "pentingnya_fitur": pd.Series(model.feature_importances_, index=X.columns),
    }
