import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from data_preprocessing import load_and_preprocess_data


def train_models():
    # Data load & preprocess
    X_train, X_test, y_train, y_test, preprocessor = load_and_preprocess_data()

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    results = {}

    for name, model in models.items():
        print(f"\n--- {name} Results ---")
        
        # ✅ wrap model with preprocessor
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ])
        
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        print("Accuracy:", acc)
        print(classification_report(y_test, y_pred))

        results[name] = acc

        # Save full pipeline
        joblib.dump(pipeline, f"Models/{name.replace(' ', '_').lower()}_model.pkl")

    # Show best model
    best_model = max(results, key=results.get)
    print("\n✅ Best Model:", best_model, "with Accuracy:", results[best_model])


if __name__ == "__main__":
    train_models()
