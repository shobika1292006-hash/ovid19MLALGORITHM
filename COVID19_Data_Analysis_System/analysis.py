import pandas as pd

def calculate_kpis(df):
    """
    Calculates key performance indicators.
    Assuming the data is cumulative, we take the maximum value per country.
    """
    # Ensure Date is datetime
    if not pd.api.types.is_datetime64_any_dtype(df['Date']):
        df['Date'] = pd.to_datetime(df['Date'])
        
    latest_data = df.loc[df.groupby('Country')['Date'].idxmax()]
    
    total_confirmed = latest_data['Confirmed_Cases'].sum()
    total_recovered = latest_data['Recovered_Cases'].sum()
    total_deaths = latest_data['Deaths'].sum()
    total_active = latest_data['Active_Cases'].sum()
    
    recovery_rate = (total_recovered / total_confirmed * 100) if total_confirmed > 0 else 0
    death_rate = (total_deaths / total_confirmed * 100) if total_confirmed > 0 else 0
    active_rate = (total_active / total_confirmed * 100) if total_confirmed > 0 else 0
    
    num_days = (df['Date'].max() - df['Date'].min()).days + 1
    avg_daily_cases = total_confirmed / num_days if num_days > 0 else 0
    avg_daily_recoveries = total_recovered / num_days if num_days > 0 else 0
    avg_daily_deaths = total_deaths / num_days if num_days > 0 else 0
    
    return {
        "Total Confirmed": int(total_confirmed),
        "Total Recovered": int(total_recovered),
        "Total Deaths": int(total_deaths),
        "Total Active": int(total_active),
        "Recovery Rate (%)": round(recovery_rate, 2),
        "Death Rate (%)": round(death_rate, 2),
        "Active Case Rate (%)": round(active_rate, 2),
        "Avg Daily Cases": round(avg_daily_cases, 2),
        "Avg Daily Recoveries": round(avg_daily_recoveries, 2),
        "Avg Daily Deaths": round(avg_daily_deaths, 2)
    }

def get_country_analysis(df):
    latest_data = df.loc[df.groupby('Country')['Date'].idxmax()]
    return latest_data[['Country', 'Confirmed_Cases', 'Recovered_Cases', 'Deaths', 'Active_Cases']].sort_values(by='Confirmed_Cases', ascending=False)

def get_trend_analysis(df, period='D'):
    """
    period: 'D' for Daily, 'W' for Weekly, 'M' for Monthly
    """
    # Sum across all countries per date
    daily_data = df.groupby('Date')[['Confirmed_Cases', 'Recovered_Cases', 'Deaths', 'Active_Cases']].sum().reset_index()
    if period == 'D':
        return daily_data
    else:
        resampled = daily_data.set_index('Date').resample(period).max().reset_index()
        return resampled

def get_highest_lowest_days(df):
    # Calculate daily new cases (since data is cumulative)
    daily_data = df.groupby('Date')['Confirmed_Cases'].sum().reset_index()
    daily_data = daily_data.sort_values('Date')
    daily_data['New_Cases'] = daily_data['Confirmed_Cases'].diff().fillna(daily_data['Confirmed_Cases'])
    
    highest_day = daily_data.loc[daily_data['New_Cases'].idxmax()]
    lowest_day = daily_data.loc[daily_data['New_Cases'].idxmin()]
    
    return highest_day, lowest_day
