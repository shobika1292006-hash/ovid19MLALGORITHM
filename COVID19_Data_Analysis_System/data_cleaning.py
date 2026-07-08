import pandas as pd
import numpy as np

def clean_data(df):
    """
    Cleans the COVID-19 dataset.
    - Handles missing values
    - Removes duplicates
    - Formats dates
    - Converts data types
    """
    cleaned_df = df.copy()
    
    # 1. Remove duplicates
    cleaned_df = cleaned_df.drop_duplicates()
    
    # 2. Date formatting
    cleaned_df['Date'] = pd.to_datetime(cleaned_df['Date'])
    
    # 3. Handle missing values
    numeric_cols = ['Confirmed_Cases', 'Recovered_Cases', 'Deaths', 'Active_Cases', 'Tests_Conducted']
    for col in numeric_cols:
        if col in cleaned_df.columns:
            # Forward fill first (as it's time series), then fill remaining NaNs with 0
            cleaned_df[col] = cleaned_df[col].ffill().fillna(0)
            
            # 4. Data type conversion
            cleaned_df[col] = cleaned_df[col].astype(int)
            
    return cleaned_df

def get_cleaning_summary(original_df, cleaned_df):
    """
    Returns a dictionary with summary statistics before and after cleaning.
    """
    summary = {
        "original_rows": len(original_df),
        "cleaned_rows": len(cleaned_df),
        "duplicates_removed": len(original_df) - len(original_df.drop_duplicates()),
        "original_missing": original_df.isnull().sum().to_dict(),
        "cleaned_missing": cleaned_df.isnull().sum().to_dict()
    }
    return summary
