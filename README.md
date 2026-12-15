For the full paper read "Electricity Forecasting Full Paper.pdf" on the main branch or use this link https://docs.google.com/document/d/12QTVQ_sm8MieKW5UHPuyGSd5a8vsEhoJExL_0TKyK8s/edit?usp=sharing

Presentation Slides: https://canva.link/yhercyv4n4ye2wy

### Summary 

#### Introduction and Literature Review: 

The electricity market in Victoria is worth approximately 6 billion dollars a year. Most of this electricity is produced using fossil fuels. 
If too much electricity is produced, not only will it use up fossil fuels, it also increases damage to the environment. 
If not enough electricity is produced then we won’t have enough for our day to day lives. 
Moreover, electricity demand varies by time of the day, by season, by temperature etc. 
Therefore, electricity demand forecasting is essential in determining how much electricity to generate every hour. 

From past literature we learned that calendar and temperature are very important for electricity demand forecasting. 
Recent demand carries most of the short term signals. 
In some literature XGBoost was used to forecast demand. Moreover, the rise of rooftop solar has reduced the demand for electricity in Victoria. 

Gap: Most studies use these features but do not rank their importance. Moreover, studies do not talk about the importance of rainfall, humidity and wind. 

#### Research Question: 

Which features are needed by machine learning models to forecast hourly electricity demand in Victoria and which have the most predictive importance?

#### Data: 

The data was obtained from OpenMetero, Australian Energy Market Operator and Australian Government Clean Energy Regulator. 
We converted 5 minute demand data from AEMO to hourly demand. This is our target variable. 
Our features can be divided into 3 categories: historical demand, atmospheric variables and calendar variables.

#### EDA:

Our EDA showed that demand had a cyclical pattern with hour of the day, with demand peaking at 6pm. Demand also showed a strong relationship with temperature. 
As temperature increased, demand for electricity also increased. 

#### Feature Engineering: 

Electricity demand has strong autocorrelation. 
Therefore, historical demand features were created: demand 1 hour ago, demand 2 hours ago, demand 1 day ago, demand 2 days ago and demand 1 week ago. 
Including these features should allow the models to capture recent patterns in demand. 

#### Models: 

We created 5 machine learning models to forecast demand: 
Random Forest, Support Vector Machine, Multi-layer Perceptron, XGBoost and LightGBM. 
2011-2024 were used for training and 2025 to 2026 data were used for testing. 

#### Model Selection: 

The LightGBM performed the best for forecasting electricity demand. 
Therefore, feature importance analysis was performed on the LightGBM. 
Demand 1 hour ago showed the most predictive importance for forecasting hourly electricity demand, and the predictive importance of the other features were difficult to interpret. 
As a result, the LightGBM was trained without historical demand features; only atmospheric and calendar variables were used. 
The LightGBM produced a test r^2 of 0.850 and training r2 of 0.956. The test MAE was 357MW and RMSE was 461MW. 
Including historical demand, our model increased the test r2 score by 15.5%, reduced test MAE by 69.7% and reduced test RMSE by 65.7%. 
Therefore, demand has very strong autocorrelation and demand 1 hour ago is a very important feature for forecasting short term electricity demand in Victoria. 

#### Conclusion: 

From the results, we can conclude that demand for 1 hour has the most predictive importance, followed by hour of the day, solar radiation,
with temperature and calendar features (month, day of week) essential when recent demand is unavailable. Rainfall variables, year and rooftop solar capacity have 
negligible predictive influence in either model and could be removed with little loss of accuracy.

#### Limitations: 

Neither model underfits. Both show some overfitting without lags (LightGBM train R² 0.956 against test 0.850) and under-forecast the test period by about 4% on average, 
which suggests the level of demand shifted after 2024. With lags this bias disappears (within ±0.4%). 
Because the with-lag models use demand from one hour earlier, they represent one-hour-ahead forecasting; these results should not be read as day-ahead accuracy. 
Permutation importance can also understate individual features that are strongly correlated, such as the lagged-demand variables.
Moreover, demand 1 hour ago also includes the effect of temperature and other variables and thus can cause problems with multicollinearity. 
Moreover, the hourly demand variable is not raw data. It was made from 5-minute demand data. 






### LightGBM & MLP code (Ziqi Zhou)

- `same_features_lag_comparison.ipynb`: the 1-hour-ahead comparison. It uses the same 16 features and the same split as the Random Forest notebook (train 2011–2024, test January 2025 – July 2026). LightGBM, the MLP and Random Forest are each fitted with and without the five demand lags (1, 2, 24, 48 and 168 hours earlier) and compared with naive forecasts. The notebook also computes permutation importance for LightGBM and the MLP.
- `hourly_demand_variables.ipynb`: the day-ahead check, where all demand lags are at least 24 hours old. Five feature groups (calendar, temperature, other weather, lagged demand and rooftop solar) are tested by adding them one at a time and by leaving out one group at a time, with both LightGBM and the MLP. It also makes the EDA figures (daily demand profile, U-shaped temperature response and correlations).

Both notebooks read `Final_vic_merged_dataset.csv`, which is unzipped from `Final_vic_merged_dataset.zip`, and need `pandas`, `scikit-learn`, `lightgbm`, `torch`, `holidays` and `matplotlib`. Seeds: LightGBM 42, MLP 0.
