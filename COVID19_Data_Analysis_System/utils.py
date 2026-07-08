import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_sample_covid_data(filepath="covid_data.csv", num_records=1000):
    """
    Generates a realistic sample dataset for COVID-19 containing at least 1000 records.
    Fields: Date, Country, Confirmed_Cases, Recovered_Cases, Deaths, Active_Cases, Tests_Conducted
    """
    # If the file already exists, do not overwrite
    if os.path.exists(filepath):
        return
        
    np.random.seed(42)
    
    countries = ['USA', 'India', 'Brazil', 'UK', 'Russia', 'France', 'Germany', 'Italy', 'Spain', 'Argentina']
    
    # Generate dates
    start_date = datetime(2020, 1, 1)
    # Give roughly 100 days per country to get 1000 records
    dates = [start_date + timedelta(days=i) for i in range(100)]
    
    data = []
    
    for country in countries:
        # Initial conditions for each country
        base_cases = np.random.randint(1000, 50000)
        daily_growth_mean = np.random.uniform(0.01, 0.05)
        
        current_cases = base_cases
        
        for date in dates:
            # Simulate daily growth
            growth_rate = max(0, np.random.normal(daily_growth_mean, 0.02))
            new_cases = int(current_cases * growth_rate)
            current_cases += new_cases
            
            # Simulate recoveries and deaths
            recovery_rate = np.random.uniform(0.80, 0.95)
            death_rate = np.random.uniform(0.01, 0.03)
            
            recovered = int(current_cases * recovery_rate)
            deaths = int(current_cases * death_rate)
            active = current_cases - recovered - deaths
            
            # Simulate testing
            tests = current_cases * np.random.randint(2, 10)
            
            # Add some occasional missing values to simulate real-world data (to test data cleaning)
            if np.random.rand() < 0.02:
                recovered = np.nan
            if np.random.rand() < 0.01:
                deaths = np.nan
            
            data.append({
                "Date": date.strftime("%Y-%m-%d"),
                "Country": country,
                "Confirmed_Cases": current_cases,
                "Recovered_Cases": recovered,
                "Deaths": deaths,
                "Active_Cases": active,
                "Tests_Conducted": tests
            })
            
    df = pd.DataFrame(data)
    
    # Introduce some duplicates for the data cleaning module to handle
    duplicates = df.sample(n=15, random_state=42)
    df = pd.concat([df, duplicates], ignore_index=True)
    
    df.to_csv(filepath, index=False)
    print(f"Generated sample dataset at {filepath} with {len(df)} records.")

def load_data(filepath="covid_data.csv"):
    """
    Loads the COVID-19 dataset.
    """
    if not os.path.exists(filepath):
        generate_sample_covid_data(filepath)
    return pd.read_csv(filepath)
