# Tobacco Use and Mortality Analysis
# This script performs a comprehensive analysis of smoking trends, costs, and
# health impacts in England from 2004-2015, based on the provided datasets.


# 1. IMPORT LIBRARIES


# 2. DATA LOADING AND PREPARATION
# ---------------------------------

print("Step 1: Loading and preparing data...")

# Load all the provided datasets
try:
    admissions_df = pd.read_csv('admissions.csv')
    fatalities_df = pd.read_csv('fatalities.csv')
    metrics_df = pd.read_csv('metrics.csv')
    prescriptions_df = pd.read_csv('prescriptions.csv')
    smokers_df = pd.read_csv('smokers.csv')
    print("All CSV files loaded successfully.")
except FileNotFoundError as e:
    print(f"Error loading data: {e}. Please ensure all CSV files are in the same directory.")
    exit()

# Helper Function to Standardize Year
def standardize_year(year_str):
    """Takes a year string (e.g., '2014/15' or '2014') and returns the first year as an integer."""
    try:
        if isinstance(year_str, str) and '/' in year_str:
            return int(year_str.split('/')[0])
        return int(year_str)
    except (ValueError, TypeError):
        return None

#  Function to clean and prepare a DataFrame's year and value columns
def prepare_health_data(df):
    """Cleans year and explicitly converts 'Value' column to numeric before any processing."""
    df['Year'] = df['Year'].apply(standardize_year)
    # CRITICAL FIX: Convert 'Value' to numeric immediately, coercing errors to NaN
    df['Value'] = pd.to_numeric(df['Value'], errors='coerce')
    # Drop rows where year or value is invalid
    df.dropna(subset=['Year', 'Value'], inplace=True)
    df['Year'] = df['Year'].astype('int64')
    return df

#  Process Fatalities Data
fatalities_df = prepare_health_data(fatalities_df)
smoking_fatalities = fatalities_df[
    (fatalities_df['Metric'] == 'Attributable number') &
    (fatalities_df['Sex'].isin(['Male', 'Female']))
]
fatalities_agg = smoking_fatalities.groupby('Year')['Value'].sum().reset_index().rename(columns={'Value': 'TotalSmokingDeaths'})

#  Process Admissions Data
admissions_df = prepare_health_data(admissions_df)
smoking_admissions = admissions_df[
    (admissions_df['Metric'] == 'Attributable number') &
    (admissions_df['Sex'].isin(['Male', 'Female']))
]
admissions_agg = smoking_admissions.groupby('Year')['Value'].sum().reset_index().rename(columns={'Value': 'TotalAdmissions'})

#  Process other datasets
smokers_df['Year'] = smokers_df['Year'].apply(standardize_year).dropna().astype('int64')
smokers_agg = smokers_df[smokers_df['Method'] == 'Weighted'].groupby('Year')['16 and Over'].mean().reset_index().rename(columns={'16 and Over': 'SmokerPercentage'})

prescriptions_df['Year'] = prescriptions_df['Year'].apply(standardize_year).dropna().astype('int64')
prescriptions_agg = prescriptions_df[['Year', 'All Pharmacotherapy Prescriptions', 'Net Ingredient Cost of All Pharmacotherapies']].rename(columns={'All Pharmacotherapy Prescriptions': 'TotalPrescriptions', 'Net Ingredient Cost of All Pharmacotherapies': 'TotalPrescriptionCost'})

metrics_df.columns = metrics_df.columns.str.replace('\n', ' ').str.strip()
metrics_df['Year'] = metrics_df['Year'].apply(standardize_year).dropna().astype('int64')
metrics_agg = metrics_df[['Year', 'Tobacco Price Index', 'Affordability of Tobacco Index']].rename(columns={'Tobacco Price Index': 'TobaccoPriceIndex', 'Affordability of Tobacco Index': 'AffordabilityIndex'})

#  Merge all datasets into one master DataFrame
df_list = [fatalities_agg, admissions_agg, smokers_agg, prescriptions_agg, metrics_agg]
master_df = df_list[0]
for df in df_list[1:]:
    master_df = pd.merge(master_df, df, on='Year', how='outer')

#  Filter to the project's specified time range
master_df = master_df[(master_df['Year'] >= 2004) & (master_df['Year'] <= 2015)].copy()
master_df.sort_values('Year', inplace=True)

#  Data Cleaning, Type Conversion, and Imputation
for col in master_df.columns:
    if master_df[col].dtype == 'object':
        master_df[col] = pd.to_numeric(master_df[col], errors='coerce')

master_df.ffill(inplace=True)
master_df.bfill(inplace=True)

# Final Validation Checks
if len(master_df) < 4:
    print("\nError: Not enough data to build a predictive model after filtering.")
    exit()
if master_df.isnull().sum().sum() > 0:
    print("\nError: Could not resolve all missing values. Halting execution.")
    exit()

print("\nData preparation and merging complete for years 2004-2015.")
print("Master DataFrame Head:")
print(master_df.head())


# 3. EXPLORATORY DATA ANALYSIS (EDA)

print("\nStep 2: Performing Exploratory Data Analysis...")

plt.style.use('seaborn-v0_8-whitegrid')
fig, axes = plt.subplots(3, 2, figsize=(18, 16))
fig.suptitle('Tobacco Use and Health Trends (2004-2015)', fontsize=20)

axes[0, 0].plot(master_df['Year'], master_df['TotalSmokingDeaths'] / 1000, marker='o', color='r')
axes[0, 0].set_title('Total Deaths Attributable to Smoking')
axes[0, 0].set_ylabel('Deaths (in thousands)')

axes[0, 1].plot(master_df['Year'], master_df['TotalAdmissions'] / 1000, marker='o', color='orange')
axes[0, 1].set_title('Total Admissions Attributable to Smoking')
axes[0, 1].set_ylabel('Admissions (in thousands)')

axes[1, 0].plot(master_df['Year'], master_df['SmokerPercentage'], marker='o', color='b')
axes[1, 0].set_title('Percentage of Population Who Are Smokers')
axes[1, 0].set_ylabel('Percentage (%)')

axes[1, 1].plot(master_df['Year'], master_df['TotalPrescriptions'], marker='o', color='purple')
axes[1, 1].set_title('Smoking Cessation Prescriptions')
axes[1, 1].set_ylabel('Number of Prescriptions')

axes[2, 0].plot(master_df['Year'], master_df['TobaccoPriceIndex'], marker='o', color='g')
axes[2, 0].set_title('Tobacco Price Index')
axes[2, 0].set_ylabel('Price Index')

axes[2, 1].plot(master_df['Year'], master_df['AffordabilityIndex'], marker='o', color='brown')
axes[2, 1].set_title('Affordability of Tobacco Index')
axes[2, 1].set_ylabel('Affordability Index')

for ax in axes.flat:
    ax.set_xlabel('Year')
    ax.grid(True)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('trends_over_time.png')
print("Saved time series plots to 'trends_over_time.png'")

plt.figure(figsize=(12, 8))
sns.heatmap(master_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix of All Variables')
plt.savefig('correlation_heatmap.png')
print("Saved correlation heatmap to 'correlation_heatmap.png'")


# 4. MACHINE LEARNING MODELING

print("\nStep 3: Building and Evaluating Machine Learning Models...")

X = master_df.drop(['TotalSmokingDeaths', 'Year'], axis=1)
y = master_df['TotalSmokingDeaths'].values.reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# --- Feature and Target Scaling for Numerical Stability
x_scaler = StandardScaler()
y_scaler = StandardScaler()

X_train_scaled = x_scaler.fit_transform(X_train)
X_test_scaled = x_scaler.transform(X_test)
y_train_scaled = y_scaler.fit_transform(y_train)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42)
}

print("\nModel Performance (predicting total smoking deaths):")
for name, model in models.items():
    model.fit(X_train_scaled, y_train_scaled.ravel())
    y_pred_scaled = model.predict(X_test_scaled)
    y_pred_inv = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1))

    mae = mean_absolute_error(y_test, y_pred_inv)
    mse = mean_squared_error(y_test, y_pred_inv)
    r2 = r2_score(y_test, y_pred_inv)

    print(f"\n--- {name} ---")
    print(f"Mean Absolute Error (MAE): {mae:,.0f} deaths")
    print(f"Mean Squared Error (MSE): {mse:,.0f}")
    print(f"R-squared: {r2:.2f}")


# 5. MODEL INTERPRETATION

print("\nStep 4: Interpreting Model Results...")

rf_model = models['Random Forest Regressor']
feature_importances = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nFeature Importances from Random Forest:")
print(feature_importances)

plt.figure(figsize=(10, 6))
sns.barplot(x='importance', y='feature', data=feature_importances, palette='viridis', hue='feature', legend=False)
plt.title('Feature Importance for Predicting Smoking Deaths')
plt.xlabel('Importance Score')
plt.ylabel('Features')
plt.tight_layout()
plt.savefig('feature_importance.png')
print("Saved feature importance plot to 'feature_importance.png'")

print("\n\nAnalysis complete. Check the console for results and saved plot images.")

