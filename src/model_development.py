# model development
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
import optuna
import joblib
import yaml
import json
with open("params.yaml") as f:
            config = yaml.safe_load(f)
# training data path
train_path = 'data/train.csv'
# model save path
model_path = 'model/bike_maintenance_model.pkl'

def load_data(train_path):
    """Load training data from CSV file."""
    train_df = pd.read_csv(train_path)
    train_df.drop_duplicates(inplace=True,ignore_index=True)
    X = train_df.iloc[:,1:-1]
    y = train_df.iloc[:,-1]
    return X, y
 

def create_pipeline(trial,cat_cols, num_cols):
    """Create a machine learning pipeline."""
    # Define the model using the exact method
    model = xgb.XGBClassifier(
        tree_method='exact',
        max_depth=trial.suggest_int("max_depth", 3, 10),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3),
        n_estimators=trial.suggest_int("n_estimators", 50, 300),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
        verbosity=0,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    preprocessor = ColumnTransformer([
        ("onehot",OneHotEncoder(sparse_output=False),cat_cols),
        ("scaler", StandardScaler(),num_cols)
                            ],
                            remainder='passthrough' 
                            )


    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model",model)
    ])
    return pipeline
def objective(trial):
    pipeline = create_pipeline(trial, cat_cols, num_cols)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    score = cross_val_score(pipeline, X, y, cv=cv, scoring='accuracy').mean()
    return score



if __name__ == "__main__":
    # Load data
    X, y = load_data(train_path)
    cat_cols = X.select_dtypes(include='object').columns.tolist()
    num_cols = X.select_dtypes(include=['int', 'float']).columns.tolist()

    # Run Bayesian optimization
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=30)

    print("Best trial:")
    print(study.best_trial)

    # Train best pipeline
    best_trial = study.best_trial
    best_pipeline = create_pipeline(best_trial, cat_cols, num_cols)
    best_pipeline.fit(X, y)

    # Save best model
    joblib.dump(best_pipeline, model_path)
    with open("best_model_metrics.json", "w") as f:
        json.dump(best_trial, f, indent=4)
    print("Best model saved to:", model_path)