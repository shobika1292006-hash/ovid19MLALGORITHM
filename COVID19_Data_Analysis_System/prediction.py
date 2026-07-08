import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

def prepare_data_for_prediction(df, target_col='Confirmed_Cases'):
    """
    Prepares data by aggregating globally by date and using 'Days_Since_Start' as feature.
    """
    daily_data = df.groupby('Date')[target_col].sum().reset_index()
    daily_data = daily_data.sort_values('Date')
    
    # Feature engineering
    daily_data['Days_Since_Start'] = (daily_data['Date'] - daily_data['Date'].min()).dt.days
    
    X = daily_data[['Days_Since_Start']]
    y = daily_data[target_col]
    
    return X, y, daily_data

def train_and_evaluate_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42)
    }
    
    results = []
    trained_models = {}
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        results.append({
            "Model": name,
            "MAE": round(mae, 2),
            "MSE": round(mse, 2),
            "RMSE": round(rmse, 2),
            "R² Score": round(r2, 4)
        })
        
        trained_models[name] = model
        
    results_df = pd.DataFrame(results)
    best_model_name = results_df.loc[results_df['R² Score'].idxmax()]['Model']
    
    return results_df, trained_models, best_model_name

def predict_future(model, latest_day, days_to_predict):
    future_days = np.array([[latest_day + i] for i in range(1, days_to_predict + 1)])
    predictions = model.predict(future_days)
    return predictions, future_days

def plot_predictions(daily_data, future_days, predictions, target_col='Confirmed_Cases'):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(daily_data['Days_Since_Start'], daily_data[target_col], label="Historical Data", color='blue')
    ax.plot(future_days, predictions, label="Predictions", color='red', linestyle='--')
    
    ax.set_title("COVID-19 Cases Prediction", fontsize=14, fontweight='bold')
    ax.set_xlabel("Days Since Start", fontsize=12)
    ax.set_ylabel(target_col, fontsize=12)
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    return fig
