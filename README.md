# Tobacco-Use-Mortality-Predictive-Analysis
This project involves using machine learning to analyze the relationship between tobacco use and mortality rates. The goal is to predict the likelihood of mortality based on various factors related to tobacco use.


1.Project Objective
  The primary objective was to investigate the statistical relationship between tobacco use, its associated costs, public health interventions, and mortality rates in England for the period of 2004-2015. The goal was to build a robust machine learning model capable of predicting the total number of deaths attributable to smoking based on a variety of socio-economic and health-related factors.
2. Data Sources and Preparation
  The analysis integrated data from five CSV files: fatalities.csv, admissions.csv, smokers.csv, prescriptions.csv, and metrics.csv.
  The data preparation pipeline involved several key steps:
  1.	Loading & Cleaning: Each dataset was loaded, and a robust cleaning function was applied to standardize year formats and convert key Value columns to a numeric type, eliminating errors from non-numeric entries.
  2.	Specific Data Aggregation: Data from fatalities.csv and admissions.csv was carefully filtered to aggregate only the figures specifically listed as 'Attributable number' for both male and female sexes, ensuring analytical accuracy.
  3.	Merging: All five processed datasets were merged into a single master DataFrame using the 'Year' as the common key.
  4.	Time-Framing: The master DataFrame was filtered to include data only within the project's scope of 2004 to 2015.
  5.	Imputation: Any remaining missing data points were filled using forward-fill and back-fill methods to create a complete, continuous dataset for modeling.
3. Exploratory Data Analysis (EDA)
  Visual analysis of the prepared data revealed several significant trends:
  •	Declining Smoking Rates and Deaths: A clear downward trend was observed in both the percentage of the population who smoke and the total number of smoking-attributable deaths over the 12-year period.
  •	Economic Factors: Conversely, the Tobacco Price Index showed a consistent and steep increase over the same period, suggesting a strong negative correlation with smoking prevalence.
  •	Correlations: A heatmap analysis confirmed these relationships statistically. Key findings from the correlation matrix include:
  •	A very strong positive correlation (+0.96) between hospital admissions and deaths.
  •	A strong negative correlation (-0.95) between the smoker percentage and the tobacco price index.
  •	A strong positive correlation (+0.94) between the smoker percentage and the total number of smoking deaths.
  These initial findings strongly suggested that the selected features were well-suited for building a predictive model.
4. Predictive Modeling
  To predict the total number of smoking deaths, a supervised machine learning approach was employed.
  •	Features (X): TotalAdmissions, SmokerPercentage, TotalPrescriptions, TotalPrescriptionCost, TobaccoPriceIndex, AffordabilityIndex.
  •	Target (y): TotalSmokingDeaths.
  Methodology:
  1.	Data Scaling: To ensure numerical stability and prevent errors from widely varying data scales, both the features and the target variable were scaled using the StandardScaler.
  2.	Train-Test Split: The dataset was split into a training set (70%) and a testing set (30%) to evaluate model performance on unseen data.
  3.	Model Training: Two regression models were trained on the scaled data: a Linear Regression model and a Random Forest Regressor.
5. Results and Performance
  Both models performed well, but the Linear Regression model was clearly superior. The performance metrics, calculated on the original unscaled data for clear interpretation, were as follows:
  Model	Mean Absolute Error (MAE)	R-squared
  Linear Regression	4,422 deaths	0.90
  Random Forest Regressor	5,228 deaths	0.85
  The R-squared value of 0.90 indicates that the Linear Regression model successfully explains 90% of the variability in smoking-related deaths, which is an excellent result. The MAE shows that the model's predictions were, on average, off by only 4,422 deaths.
6. Model Interpretation
  The Random Forest model was used to evaluate the importance of each feature in predicting mortality. The findings were highly logical:
  1.	Smoker Percentage (32.8%): Unsurprisingly, the percentage of the population that smokes was the most significant predictor.
  2.	Tobacco Price Index (28.7%): The rising price of tobacco was the second most important factor, highlighting the impact of economic policy on public health outcomes.
  3.	Affordability Index (20.4%): Closely related to price, this metric confirms that as tobacco becomes less affordable, mortality rates tend to decrease.
7. Conclusion
  This project successfully demonstrates the power of machine learning in public health analysis. By cleaning and integrating multiple disparate datasets, we built a highly accurate Linear Regression model (R²=0.90) that can reliably predict smoking-attributable mortality.
  The analysis confirms that public health outcomes are strongly tied to a combination of population behavior (smoker percentage) and economic policy (price and affordability). The developed model and the insights from this report can serve as valuable tools for policymakers to forecast the potential impacts of future health and economic interventions.
