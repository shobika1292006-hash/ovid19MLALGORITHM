import streamlit as st
import pandas as pd
import numpy as np
import os

# Import modules
from utils import load_data
from data_cleaning import clean_data, get_cleaning_summary
from analysis import calculate_kpis, get_country_analysis, get_trend_analysis, get_highest_lowest_days
from visualization import (plot_trend_line, plot_country_bar, plot_monthly_cases, 
                           plot_rates_pie, plot_histogram, plot_scatter, plot_correlation_matrix)
from prediction import prepare_data_for_prediction, train_and_evaluate_models, predict_future, plot_predictions

# Page config
st.set_page_config(page_title="COVID-19 Analysis System", layout="wide", page_icon="🦠")

# Define Data Path
DATA_PATH = "covid_data.csv"

# Session State for Data
if 'raw_data' not in st.session_state:
    st.session_state['raw_data'] = load_data(DATA_PATH)
if 'cleaned_data' not in st.session_state:
    st.session_state['cleaned_data'] = None

st.sidebar.title("🦠 COVID-19 Analysis")
st.sidebar.markdown("Professional Data Analysis & Prediction System")

# Navigation
pages = [
    "Home", 
    "Dataset Upload", 
    "Data Cleaning", 
    "Insights Dashboard",
    "Analysis Dashboard", 
    "Visualization Dashboard", 
    "Prediction Dashboard", 
    "Download Reports"
]
choice = st.sidebar.radio("Navigation", pages)

st.sidebar.markdown("---")
st.sidebar.info("Designed for COVID-19 Trend Analysis and Forecasting.")

def main():
    if choice == "Home":
        st.title("🦠 COVID-19 Data Analysis and Prediction System")
        st.markdown("""
        Welcome to the **COVID-19 Data Analysis and Prediction System**.
        
        This professional application allows you to:
        - Upload and clean COVID-19 datasets
        - View automated statistical insights
        - Perform deep exploratory data analysis (EDA)
        - Visualize trends with interactive charts
        - Predict future cases using Machine Learning models
        
        Use the **Navigation sidebar** to explore the different modules.
        """)
        
        st.image("https://images.unsplash.com/photo-1584036561566-baf8f5f1b144?ixlib=rb-4.0.3&auto=format&fit=crop&w=1000&q=80", use_container_width=True)

    elif choice == "Dataset Upload":
        st.title("📂 Dataset Upload")
        st.markdown("Upload your own COVID-19 dataset or use the default generated dataset.")
        
        uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.session_state['raw_data'] = df
                st.session_state['cleaned_data'] = None # Reset cleaned data
                st.success("File successfully uploaded!")
            except Exception as e:
                st.error(f"Error loading file: {e}")
                
        st.subheader("Raw Data Preview")
        st.dataframe(st.session_state['raw_data'].head(50))
        st.write(f"**Shape:** {st.session_state['raw_data'].shape}")

    elif choice == "Data Cleaning":
        st.title("🧹 Data Cleaning")
        
        raw_df = st.session_state['raw_data']
        
        if st.button("Clean Data"):
            with st.spinner("Cleaning data..."):
                cleaned_df = clean_data(raw_df)
                st.session_state['cleaned_data'] = cleaned_df
                
                summary = get_cleaning_summary(raw_df, cleaned_df)
                
                st.success("Data Cleaning Complete!")
                
                col1, col2, col3 = st.columns(3)
                col1.metric("Original Rows", summary["original_rows"])
                col2.metric("Cleaned Rows", summary["cleaned_rows"])
                col3.metric("Duplicates Removed", summary["duplicates_removed"])
                
                st.subheader("Missing Values Before & After")
                missing_df = pd.DataFrame({
                    "Original Missing": pd.Series(summary["original_missing"]),
                    "Cleaned Missing": pd.Series(summary["cleaned_missing"])
                })
                st.dataframe(missing_df)
                
                st.subheader("Cleaned Data Preview")
                st.dataframe(cleaned_df.head())

    elif choice == "Insights Dashboard":
        st.title("💡 COVID-19 Insights Dashboard")
        
        df = st.session_state['cleaned_data'] if st.session_state['cleaned_data'] is not None else st.session_state['raw_data']
        
        # Interactive Filters
        countries = ["All"] + list(df['Country'].unique())
        selected_country = st.sidebar.selectbox("Filter by Country", countries)
        
        filtered_df = df if selected_country == "All" else df[df['Country'] == selected_country]
        
        kpis = calculate_kpis(filtered_df)
        
        st.markdown("### Key Performance Indicators")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Confirmed Cases", f"{kpis['Total Confirmed']:,}")
        col2.metric("Total Recoveries", f"{kpis['Total Recovered']:,}")
        col3.metric("Total Deaths", f"{kpis['Total Deaths']:,}")
        
        col4, col5, col6 = st.columns(3)
        col4.metric("Recovery Rate", f"{kpis['Recovery Rate (%)']}%")
        col5.metric("Death Rate", f"{kpis['Death Rate (%)']}%")
        col6.metric("Active Case Rate", f"{kpis['Active Case Rate (%)']}%")
        
        st.markdown("---")
        st.markdown("### Automated Insights")
        
        # Determine trend based on last 7 days
        filtered_df = filtered_df.sort_values('Date')
        daily = filtered_df.groupby('Date')['Confirmed_Cases'].sum().reset_index()
        if len(daily) > 7:
            recent_diff = daily.iloc[-1]['Confirmed_Cases'] - daily.iloc[-8]['Confirmed_Cases']
            trend = "Increasing" if recent_diff > 0 else "Decreasing"
        else:
            trend = "Insufficient data"
            
        st.info(f"📈 **Infection Trend (Last 7 Days):** {trend}")
        
        if selected_country == "All":
            country_stats = get_country_analysis(df)
            most_affected = country_stats.iloc[0]['Country']
            least_affected = country_stats.iloc[-1]['Country']
            st.warning(f"🚨 **Most Affected Country:** {most_affected}")
            st.success(f"🛡️ **Least Affected Country:** {least_affected}")
            
    elif choice == "Analysis Dashboard":
        st.title("📊 Statistical Analysis Dashboard")
        df = st.session_state['cleaned_data'] if st.session_state['cleaned_data'] is not None else st.session_state['raw_data']
        
        st.subheader("Country-wise Summary")
        country_df = get_country_analysis(df)
        st.dataframe(country_df.style.background_gradient(cmap='Reds', subset=['Confirmed_Cases']))
        
        st.subheader("Trend Analysis")
        period = st.selectbox("Select Time Period", ["Daily", "Weekly", "Monthly"])
        p_map = {"Daily": 'D', "Weekly": 'W', "Monthly": 'ME'}
        trend_df = get_trend_analysis(df, period=p_map[period])
        st.dataframe(trend_df)
        
        st.subheader("Extreme Case Days")
        highest, lowest = get_highest_lowest_days(df)
        col1, col2 = st.columns(2)
        col1.info(f"**Highest Case Day:** {highest['Date'].strftime('%Y-%m-%d')} with {highest['New_Cases']} new cases.")
        col2.success(f"**Lowest Case Day:** {lowest['Date'].strftime('%Y-%m-%d')} with {lowest['New_Cases']} new cases.")

    elif choice == "Visualization Dashboard":
        st.title("📈 Visualization Dashboard")
        df = st.session_state['cleaned_data'] if st.session_state['cleaned_data'] is not None else st.session_state['raw_data']
        
        st.subheader("Trend Charts")
        col1, col2 = st.columns(2)
        with col1:
            st.pyplot(plot_trend_line(df, 'Confirmed_Cases', 'Confirmed Cases Trend', 'Cases', 'blue'))
        with col2:
            st.pyplot(plot_trend_line(df, 'Recovered_Cases', 'Recovery Trend', 'Recoveries', 'green'))
            
        col3, col4 = st.columns(2)
        with col3:
            st.pyplot(plot_trend_line(df, 'Deaths', 'Death Trend', 'Deaths', 'red'))
        with col4:
            st.pyplot(plot_trend_line(df, 'Active_Cases', 'Active Cases Trend', 'Active Cases', 'orange'))
            
        st.markdown("---")
        st.subheader("Distribution and Comparisons")
        col5, col6 = st.columns(2)
        with col5:
            st.pyplot(plot_country_bar(df, 'Confirmed_Cases', 'Country-wise Confirmed Cases'))
        with col6:
            st.pyplot(plot_rates_pie(df))
            
        st.markdown("---")
        st.subheader("Correlation & Histograms")
        col7, col8 = st.columns(2)
        with col7:
            st.pyplot(plot_scatter(df, 'Confirmed_Cases', 'Deaths', 'Confirmed vs Deaths'))
        with col8:
            st.pyplot(plot_correlation_matrix(df))
            
    elif choice == "Prediction Dashboard":
        st.title("🤖 Machine Learning Prediction")
        df = st.session_state['cleaned_data'] if st.session_state['cleaned_data'] is not None else st.session_state['raw_data']
        
        target = st.selectbox("Target Variable", ['Confirmed_Cases', 'Recovered_Cases', 'Deaths'])
        
        X, y, daily_data = prepare_data_for_prediction(df, target_col=target)
        
        with st.spinner("Training Models..."):
            results_df, trained_models, best_model_name = train_and_evaluate_models(X, y)
            
        st.subheader("Model Comparison")
        st.dataframe(results_df.style.highlight_max(subset=['R² Score']))
        st.success(f"Best Performing Model: **{best_model_name}**")
        
        st.markdown("---")
        st.subheader("Future Forecasting")
        model_choice = st.selectbox("Select Model for Prediction", list(trained_models.keys()))
        forecast_days = st.slider("Forecast Days", min_value=7, max_value=30, value=7)
        
        if st.button("Predict"):
            selected_model = trained_models[model_choice]
            latest_day = X['Days_Since_Start'].max()
            
            predictions, future_days = predict_future(selected_model, latest_day, forecast_days)
            
            st.pyplot(plot_predictions(daily_data, future_days.flatten(), predictions, target_col=target))
            
            # Show predicted data
            pred_df = pd.DataFrame({
                "Days Since Start": future_days.flatten(),
                f"Predicted {target}": np.round(predictions).astype(int)
            })
            st.dataframe(pred_df.T)
            
            # Option to download predictions
            csv = pred_df.to_csv(index=False)
            st.download_button(label="Download Predictions as CSV", data=csv, file_name="predictions.csv", mime="text/csv")

    elif choice == "Download Reports":
        st.title("📄 Download Reports")
        st.markdown("Export your cleaned data and analysis reports.")
        
        if st.session_state['cleaned_data'] is not None:
            csv_clean = st.session_state['cleaned_data'].to_csv(index=False)
            st.download_button("Download Cleaned Dataset (CSV)", data=csv_clean, file_name="cleaned_covid_data.csv", mime="text/csv")
        else:
            st.warning("Please clean the data first in the 'Data Cleaning' section to download the cleaned dataset.")
            
        # Analysis report export
        df = st.session_state['cleaned_data'] if st.session_state['cleaned_data'] is not None else st.session_state['raw_data']
        country_df = get_country_analysis(df)
        csv_report = country_df.to_csv(index=False)
        st.download_button("Download Country Analysis Report (CSV)", data=csv_report, file_name="country_analysis_report.csv", mime="text/csv")

if __name__ == "__main__":
    main()
