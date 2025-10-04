# model evaluation
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import joblib
import json

# training data path
test_path = 'data/test.csv'
# model path
model_path = 'model/bike_maintenance_model.pkl'
def load_data(test_path):
    """Load training data from CSV file."""
    test_df = pd.read_csv(test_path)
    test_df.drop_duplicates(inplace=True,ignore_index=True)
    X = test_df.iloc[:,2:-1]
    y = test_df.iloc[:,-1]
    return test_df, X, y

# Load the saved pipeline
def load_model(model_path):
    """Load the trained pipeline from a file."""
    return joblib.load(model_path)

def evaluate_model(pipeline, X, y):
    """Evaluate the model and print metrics."""
    y_pred = pipeline.predict(X)
    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(y, y_pred)
    recall = recall_score(y, y_pred)
    f1score = f1_score(y, y_pred)

    print(f"Accuracy score: {accuracy:.3f}")
    print(f"Precision score: {precision:.3f}")
    print(f"Recall score: {recall:.3f}")
    print(f"F1 score: {f1score:.3f}")

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1score
    }
if __name__ == "__main__":
    # Load data
    test_df, X, y = load_data(test_path)
    # Load model
    pipeline = load_model(model_path)
    # Evaluate model
    evaluated_metrics = evaluate_model(pipeline, X, y)
    with open("evaluated_metrics.json", "w") as f:
        json.dump(evaluated_metrics, f, indent=4)

    probs = pipeline.predict_proba(X)
    failure_probs = probs[:, 1]  # Probability of failure
    test_df['failure_probability'] = failure_probs
    test_df.to_csv('data/test_data_with_failure_probabilities.csv', index=False)

