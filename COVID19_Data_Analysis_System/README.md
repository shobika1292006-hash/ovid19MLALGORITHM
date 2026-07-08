# COVID-19 Data Analysis and Prediction System 🦠

## 1. Project Overview
The **COVID-19 Data Analysis and Prediction System** is a professional and interactive web application built with Python and Streamlit. It is designed to provide comprehensive insights into COVID-19 trends by cleaning data, performing statistical analyses, visualizing critical metrics, and forecasting future cases using Machine Learning models.

This system is an excellent showcase of Data Science, Machine Learning, and Web Application development skills, suitable for academic projects, portfolio additions, and resume enhancements.

## 2. Features
- **Interactive Dashboard:** Built with Streamlit for a seamless user experience.
- **Data Upload & Cleaning:** Upload custom datasets, automatically handle missing values, and remove duplicates.
- **Statistical Analysis:** Automatic calculation of KPIs (Total Cases, Active Rate, Average Daily Cases).
- **Data Visualization:** Interactive Matplotlib and Seaborn charts, including trend lines, bar charts, and heatmaps.
- **Machine Learning Prediction:** Compare Linear Regression, Random Forest, and Decision Tree models to forecast future COVID-19 cases for the next 7 to 30 days.
- **Insights Generation:** Automated text-based insights on current trends and most/least affected regions.
- **Report Export:** Download cleaned datasets and generated analysis summaries as CSV files.

## 3. Technologies Used
- **Python:** Core programming language.
- **Pandas & NumPy:** Data manipulation and numerical operations.
- **Matplotlib & Seaborn:** Data visualization.
- **Scikit-Learn:** Machine learning modeling and evaluation.
- **Streamlit:** Interactive web application framework.

## 4. Machine Learning Models Used
The prediction module implements the following models to forecast future `Confirmed_Cases`:
1. **Linear Regression:** A baseline model to capture linear trends.
2. **Random Forest Regressor:** An ensemble learning method to capture non-linear complex patterns and reduce overfitting.
3. **Decision Tree Regressor:** A tree-based model useful for capturing distinct data splits over time.

## 5. Folder Structure
```text
COVID19_Data_Analysis_System/
│
├── app.py                # Main Streamlit application
├── requirements.txt      # Project dependencies
├── README.md             # Documentation
├── covid_data.csv        # Generated/Uploaded Dataset
├── utils.py              # Data generation and loading utilities
├── data_cleaning.py      # Missing values and duplicate handling
├── analysis.py           # KPI calculations and trend analysis
├── visualization.py      # Matplotlib and Seaborn plotting functions
├── prediction.py         # Machine learning model training and forecasting
│
├── assets/
│   └── screenshots/      # Application screenshots (can be added later)
│
└── reports/              # Exported CSV reports
```

## 6. Installation Guide
1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd COVID19_Data_Analysis_System
   ```
2. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```
3. **Install the required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 7. Usage Instructions
1. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```
2. Navigate through the sidebar:
   - **Home:** Overview of the system.
   - **Dataset Upload:** Upload a `.csv` or use the default generated data.
   - **Data Cleaning:** Clean data and review changes.
   - **Insights & Analysis:** View high-level KPIs and trend analyses.
   - **Visualization:** Interact with the charts.
   - **Prediction Dashboard:** Train models and forecast cases.
   - **Download Reports:** Export cleaned data and metrics.

## 8. Dataset Description
The system automatically generates a realistic dataset with over 1000 records if no file is provided. 
Required columns for custom uploads:
- `Date` (YYYY-MM-DD)
- `Country`
- `Confirmed_Cases`
- `Recovered_Cases`
- `Deaths`
- `Active_Cases`
- `Tests_Conducted`

## 9. Dashboard Screenshots Section
*(Add screenshots of your dashboard here in `assets/screenshots/` and link them.)*
- Home Page Preview
- Visualization Dashboard
- Prediction Dashboard

## 10. Model Evaluation Explanation
Models are evaluated using industry-standard metrics:
- **MAE (Mean Absolute Error):** Average magnitude of errors in predictions.
- **MSE (Mean Squared Error):** Average squared difference between estimated values and actual value.
- **RMSE (Root Mean Squared Error):** Square root of MSE, penalizing larger errors.
- **R² Score:** Proportion of variance in the dependent variable explained by the model.

## 11. Future Enhancements
- Integration of live API data (e.g., John Hopkins CSSE, disease.sh).
- Adding Deep Learning models (LSTM/ARIMA) for enhanced time-series forecasting.
- Deployment to cloud platforms (AWS, Heroku, Streamlit Cloud).

## 12. Author Section
Developed by an AI Assistant.

## 13. License
MIT License.
