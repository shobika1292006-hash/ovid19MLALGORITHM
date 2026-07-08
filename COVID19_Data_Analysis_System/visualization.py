import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from analysis import get_trend_analysis

# Set style for professional look
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def plot_trend_line(df, column, title, ylabel, color='blue'):
    daily_data = get_trend_analysis(df, period='D')
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(daily_data['Date'], daily_data[column], color=color, linewidth=2)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig

def plot_country_bar(df, column, title, color='orange'):
    latest_data = df.loc[df.groupby('Country')['Date'].idxmax()]
    sorted_data = latest_data.sort_values(by=column, ascending=False)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x='Country', y=column, data=sorted_data, ax=ax, palette='viridis')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("Country", fontsize=12)
    ax.set_ylabel(column, fontsize=12)
    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig

def plot_monthly_cases(df):
    monthly_data = get_trend_analysis(df, period='ME') # ME is the modern pandas offset for MonthEnd
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(monthly_data['Date'].dt.strftime('%Y-%m'), monthly_data['Confirmed_Cases'], color='purple')
    ax.set_title("Monthly Cases", fontsize=14, fontweight='bold')
    ax.set_xlabel("Month", fontsize=12)
    ax.set_ylabel("Total Confirmed Cases", fontsize=12)
    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig

def plot_rates_pie(df):
    latest_data = df.loc[df.groupby('Country')['Date'].idxmax()]
    total_confirmed = latest_data['Confirmed_Cases'].sum()
    total_recovered = latest_data['Recovered_Cases'].sum()
    total_deaths = latest_data['Deaths'].sum()
    total_active = latest_data['Active_Cases'].sum()
    
    labels = ['Recovered', 'Deaths', 'Active']
    sizes = [total_recovered, total_deaths, total_active]
    colors = ['#28a745', '#dc3545', '#ffc107']
    
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=140, colors=colors)
    ax.set_title("Global Case Distribution", fontsize=14, fontweight='bold')
    return fig

def plot_histogram(df, column, title):
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(df[column], bins=30, kde=True, ax=ax, color='teal')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel(column, fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    plt.tight_layout()
    return fig

def plot_scatter(df, x_col, y_col, title):
    latest_data = df.loc[df.groupby('Country')['Date'].idxmax()]
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(x=x_col, y=y_col, hue='Country', size='Confirmed_Cases', sizes=(50, 500), data=latest_data, ax=ax, palette='Set1')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel(x_col, fontsize=12)
    ax.set_ylabel(y_col, fontsize=12)
    plt.tight_layout()
    return fig

def plot_correlation_matrix(df):
    numeric_df = df.select_dtypes(include=[np.number])
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=ax, linewidths=0.5)
    ax.set_title("Correlation Matrix", fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig
