2026 6th International Conference on Innovative Research in Applied Science, Engineering and Technology (IRASET) | 979-8-3315-4517-8/26/$31.00 ©2026 IEEE | DOI: 10.1109/IRASET68627.2026.11538489

A Comparative Study of Statistical, Machine Learning, and Deep Learning Models for Multivariate Gold Price Forecasting Daffa Farras Putra Tarigan Information Systems Department School of Information Systems Bina Nusantara University Jakarta, Indonesia 11480 daffa.tarigan001@binus.ac.id

Dhiya Tsaltsa Muharram Information Systems Department School of Information Systems Bina Nusantara University Jakarta, Indonesia 11480 dhiya.muharram@binus.ac.id

Nur Anisa Information Systems Department School of Information Systems Bina Nusantara University Jakarta, Indonesia 11480 nur.anisa001@binus.ac.id

Muhammad Wildan Information Systems Department School of Information Systems Bina Nusantara University Jakarta, Indonesia 11480 muhammad.wildan@binus.ac.id

Natalia Limantara Information Systems Department School of Information Systems Bina Nusantara University Jakarta, Indonesia 11480 nlimantara@binus.edu

Abstract—Gold price forecasting plays a critical role in financial decision-making due to gold’s function as a safe-haven asset amid macroeconomic uncertainty and market volatility. However, accurately modeling gold prices remains challenging because of the non-stationary nature of financial time series and the complex, nonlinear interactions among macroeconomic variables. This study adopts a comparative experimental design to evaluate the forecasting performance of statistical, machine learning, and deep learning approaches within a unified multivariate framework. Specifically, ARIMAX, Prophet, Long Short-Term Memory (LSTM), XGBoost, and a linear ensemble of LSTM and XGBoost are assessed using daily gold price data augmented with key macroeconomic indicators, including inflation, treasury yields, stock market performance, and oil prices. A rolling-origin time series cross-validation strategy with a fixed 730-day forecasting horizon is employed to ensure realistic evaluation and to mitigate data leakage. Forecasting accuracy is measured using MAE, RMSE, MAPE, and SMAPE. Empirical results demonstrate that machine learning and deep learning models significantly outperform traditional statistical baselines, with LSTM achieving the best standalone performance and the ensemble model providing marginal yet consistent improvements across folds. Furthermore, SHAPbased interpretability analysis reveals that short-term lagged gold prices, inflation, and long-term interest rates are the most influential drivers of price dynamics, while deep learning models implicitly capture macroeconomic effects through temporal representations. Overall, the findings highlight the effectiveness of hybrid forecasting frameworks and underscore the importance of nonlinear modeling techniques for robust gold price prediction, offering practical insights for investors, financial institutions, and policymakers.

influence investor behavior, monetary policy considerations, and overall financial market stability [3]. Consequently, accurate gold price forecasting plays an important role in supporting informed decision-making among investors, policymakers, and economists [4].

Keywords—deep learning, machine learning, gold price, forecasting, multivariate model

I. INTRODUCTION Gold has long been recognized as a strategic asset within the global financial system, serving not only as a store of value but also as an effective hedge against inflation, currency risk, and geopolitical uncertainty [1]. Historical evidence from major crises, including the 2008 global financial crisis and the COVID-19 pandemic, indicates that gold prices tend to remain resilient or increase when other markets experience significant declines [2]. In this context, gold price fluctuations not only reflect prevailing macroeconomic conditions but also

However, despite its importance, gold price modelling remains challenging due to the non-stationary nature of financial time series and the complex interactions among key macroeconomic variables, such as inflation, oil prices, stock market volatility, and treasury yields [4], [5]. For instance, while rising inflation typically drives investors toward gold to preserve asset value [6], [7], fluctuations in the 10-year US Treasury yield simultaneously alter the opportunity cost of holding non-yielding assets such as gold [8]. Furthermore, oil prices affect gold prices through their impact on inflation expectations [5], [9], while stock market performance reflects shifting risk appetites that often reinforce gold’s status as a safe-haven asset during periods of equity volatility [10]. Collectively, these nonlinear and time-varying interactions generate highly volatile and non-stationary gold price dynamics that are difficult to capture using traditional linear forecasting models. In response to these limitations, machine learning and deep learning approaches have increasingly been applied to gold price forecasting, as these data-driven approaches are capable of learning complex patterns from large volumes of historical data and accommodating nonlinear relationships [11]. Nevertheless, existing studies often adopt a fragmented focus. Some rely exclusively on conventional statistical approaches (e.g. [2], [4], [12]), others emphasize machine or deep learning approaches without cross-paradigm comparison (e.g. [9], [13]), and many limit or exclude the integration of macroeconomic variables (e.g. [2], [4], [14], [15]) . As a result, it remains unclear whether forecasting improvements stem primarily from model complexity, data representation, or the inclusion of macroeconomic information, leaving the comparative performance of statistical, machine learning, and deep learning models within a unified macroeconomic framework insufficiently explored. To address this gap, this study adopts a comparative experimental design to evaluate the forecasting performance of ARIMAX, Prophet, Long Short-Term Memory (LSTM),

979-8-3315-4517-8/26/$31.00 ©2026 IEEE Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:48:17 UTC from IEEE Xplore. Restrictions apply.

XGBoost, and a linear ensemble of LSTM and XGBoost in a multivariate daily gold price setting. The study pursues two primary objectives. First, it aims to identify the model that delivers the highest predictive accuracy under realistic forecasting conditions. Second, it examines the relative contribution of key macroeconomic variables in shaping gold price movements. To ensure robust evaluation and minimize data leakage, a rolling-origin time series cross-validation strategy with a fixed forecasting horizon is employed. This study contributes both methodologically and practically. From a methodological perspective, it provides a systematic comparison of traditional statistical models and advanced machine learning and deep learning approaches within a consistent experimental pipeline. From a practical perspective, SHAP (SHapley Additive exPlanations) analysis is employed to enhance model interpretability and to clarify how key macroeconomic indicators contribute to gold price forecasts. These findings offer empirical insights that are relevant for investors and policymakers in navigating the volatility of global gold markets. The remainder of this paper is organized as follows. Section 2 outlines the research methodology, including data sources, preprocessing procedures, and model specifications. Section 3 presents the empirical results and discussion, focusing on model performance comparisons and the interpretation of macroeconomic drivers. Finally, Section 4 concludes the paper by summarizing the main findings and highlighting potential directions for future research. II. RESEARCH METHODOLOGY A. Research Design This research utilizes a comparative experimental design, a commonly used approach in financial time series forecasting, to assess the performance of various predictive models under uniform data and validation conditions. Comparative design is the best fit or non-stationary financial series of data where no single modelling paradigm consistently dominates across any regimes [16], [17].

learning based models under the same experimental pipeline, this research proposed five forecasting strategies which are: 1.

Long Short-Term Memory (LSTM)

2.

ARIMAX

3.

XGBoost

4.

Prophet

5.

Linear Ensemble of LSTM and XGBoost

Model evaluation is performed using rolling origin time series cross validation with a fixed 730-day forecasting horizon to ensure realistic deployment conditions and mitigate data leak bias, a method frequently utilized in financial forecasting studies [17]. B. Data Sources and Scope All data series were aggregated from authoritative macroeconomic repositories, specifically FRED, Macrotrends, and Auronum, and were retrieved via an Oracle Autonomous Database (ADB) connection to ensure robust data management and accessibility. The datasets cover the following time ranges and frequencies: • Gold: Daily data from March 1968 to 2024. • CPI: Monthly data from January 1947 to 2024. • S&P 500: Monthly data from December 1927 to 2024. • Crude Oil: Monthly data from January 1946 to 2024. • Market Yield: Daily data from January 1962 to 2024. C. Data Preprocessing Different features were built using comparative forecasting techniques to account for the unique inductive biases of each algorithm [16], [19]. To capture multivariate temporal dependencies for the LSTM architecture, a 60-day sliding window technique was used, producing input tensors with dimensions of ∈ ℝ( ×60× ) where represents the batch size and the number of input features. On the other hand, to help train nonlinear interactions and long-memory effects, the XGBoost model employed a lag-based feature engineering technique that included lags of up to 30-days for both the target and all exogenous variables. In terms of statistical baselines, the ARIMAX model used standard autoregressive and moving-average components in addition to different macroeconomic variables as external regressors to guarantee stationarity. Lastly, the Prophet framework expressly allowed yearly seasonality to describe cyclical trends while incorporating key macroeconomic factors as external regressors. D. Model Configuration

Fig. 1. Research design flow.

Following Vidal & Kristjanpoller’s and Yurtsever’s Research of comparing LSTM with other models [18], [19], this research evaluates both statistical baselines and machine

Inline with controlled experimental setups suggested in previous comparative forecasting studies [17], all predictive models were trained using fixed hyperparameters throughout all validation folds to guarantee a thorough and fairly objective comparison. To reduce overfitting and exploding gradients, the Long Short-Term Memory (LSTM) network used a layered recurrent architecture with gradient clipping and dropout regularization. The ARIMAX model used an autoregressive integrated moving average with exogenous variables for statistical benchmarking. The Akaike Information Criterion (AIC) was minimized to obtain the

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:48:17 UTC from IEEE Xplore. Restrictions apply.

ideal order ( , , ). While the Prophet model was set up to handle additive trends and external regressors, specifically modeling seasonality, the XGBoost framework was tailored for nonlinear tabular data to capture intricate relationships between macroeconomic indicators.

III. RESULT AND DISCUSSIONS A. Per-Fold Forecasting Performance Through the forecasting algorithms that we have ran, the performance of all models is evaluated across four rolling validation folds, each covering a 730-day period.

1) Ensemble Construction A linear ensemble model was constructed by combining the forecasts of the two best-performing models, namely LSTM and XGBoost. The ensemble prediction was obtained using a grid search strategy, defined as:

Model

PER-FOLD MAE, RMSE, MAPE, SMAPE FOR ALL MODELS Folds

MAE

RMSE

MAPE

SMAPE

1

$11.92

$15.16

0.93%

0.94%

2

$56.04

$70.65

3.47%

3.56%

∑ ( , ̂ , ))

3

$24.08

$30.28

1.33%

1.32%

=1

4

$142.59

$180.59

6.50%

6.82%

1

$63.03

$77.55

5.15%

4.95%

2

$306.83

$376.55

18.87%

21.69%

1

∗ = arg min (

TABLE I.

LSTM

∈!

Where: ∗Is the optimal weight for the LSTM component.

ARIMAX

! = {0.10, 0.15, ..., 0.95} is the set of candidate weights for grid search. Is the number of validation folds. Represents the loss function.

F. Model Interpretability A SHAP (SHapley Additive exPlanations) analysis was carried out to clarify the macroeconomic factors impacting gold price projections in order to meet the second study aim about feature importance. The TreeExplainer algorithm was used to calculate precise Shapley values for the XGBoost model [17]. On the other hand, a SHAP-based DeepExplainer or KernelExplainer was used to approximate feature contributions for the LSTM architecture. Finding important non-linear correlations between the objective variable and exogenous economic indicators was made easier by this dual method.

$79.85

3.70%

3.62%

$415.98

$477.27

19.34%

21.95%

1

$7.17

$9.36

0.57%

0.57%

2

$45.18

$77.63

2.62%

2.71%

3

$26.72

$35.33

1.45%

1.46%

4

$175.55

$260.21

7.74%

8.40%

1

$55.74

$68.84

4.46%

4.43%

2

$266.61

$363.08

16.00%

18.47%

3

$399.77

$492.28

22.07%

19.85%

4

$131.74

$177.15

6.01%

6.27%

Prophet

E. Training and Validation Strategy Using Timeseries Split, a 4-fold expanding-window cross validation approach was used to create a strong assessment framework. Each fold was intended to predict a future horizon of 730 days. To carefully limit data leaking, models in this procedure were trained solely on historical data prior to the cutoff. Inverse transformations were used when needed to restore values to the initial price scale after the test window forecasts were generated. In accordance with measures developed in earlier gold forecasting research [16], [19], performance was then measured using Mean Absolute Error (MAE), Root Mean Square Error (RMSE), Mean Absolute Percentage Error (MAPE), and Symmetric MAPE (SMAPE).

$66.16

4

XGBoost

̂ , I s the ensemble prediction for fold i using weight ensemble weights were kept constant across all validation folds to preserve reproducibility and prevent potential data leakage.

3

B. Cross-Fold Model Comparison Average metrics across all folds reveal clear performance stratification among all models. TABLE II.

CROSS-FOLD AVERAGE PERFORMANCE METRICS

Model

MAE

RMSE

MAPE

SMAPE

LSTM

$58.66

$74.17

3.06%

3.16%

ARIMAX

$213.00

$252.85

11.76%

13.26%

XGBoost

$63.66

$95.63

3.09%

3.28%

Prophet

$213.46

$275.34

12.13%

12.26%

Deep learning and tree-based models significantly outperform linear statistical baselines, consistent with prior findings in gold forecasting literature [16], [18]. LSTM achieved the best overall performance, although its advantage over XGBoost was marginal, indicating comparable predictive capability. This result suggests that the recurring structure of the LSTM successfully reflects the intricate nonlinear dynamics and long-term temporal dependencies present in multivariate gold price movements. With performance levels similar to the LSTM, especially in terms of percentage-based errors, XGBoost came in second place overall. These findings imply that, when accompanied by thorough lag-based feature engineering, tree-based gradient boosting models continue to be very competitive for financial time-series forecasting.

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:48:17 UTC from IEEE Xplore. Restrictions apply.

C. Ensemble Performance Analysis Since the LSTM and XGBoost indicates a very strong predicting performance where XGBoost excels at temporal patterned data and LSTM excels at high volatility data, this research explored on an ensemble of both models, through Grid Search strategy this, with potential weight values ranging from 0.1 to 0.95 with an increment of 0.05, the algorithm have stated that the optimal distribution of = 0.90 for LSTM and 0.10 for XGBoost, this suggest that LSTM component provides the dominant predictive signal for this specific dataset, the ensemble model demonstrated reduced forecast error compared to its individual components in most folds.

of 3.05%, the Ensemble model (LSTM + XGBoost) outperformed the standalone LSTM (3.06%) and XGBoost (3.09%), as shown in Figure 2. In contrast, linear baseline models like ARIMAX and Prophetfailed to capture the market dynamics effectively as shown in Table 2, their error rates are significantly higher than other models. The performance gap highlights a critical finding that gold price volatility involves complex, non-linear patterns that additive and linear autoregressive models can't resolve. The Ensemble model shows that deep learning architecture is better suited for extracting latent temporal features from volatile temporal financial data than that of treebased model or linear models alone, proven with the weighting of a = 0.90. The findings on this study confirm that gold price dynamics are fundamentally characterized by nonlinear and lag-dependent interactions, intricacies that linear or additive models fail to fully encapsulate. Consequently, the observed superiority of XGBoost and the ensemble framework aligns with recent literature emphasizing the efficacy of machine learning and hybrid methodologies in this domain [17], [19]. IV. CONCLUSION

Fig. 2. Comparison of LSTM, XGBoost, and Ensemble metrics.

D. Feature Importance and Economic Interpretation Feature analysis reveals distinct predictive mechanisms for each model. For XGBoost, predictive power is dominated by short-term lagged gold prices, specifically lags 1–3, reflecting structural persistence rooted in transaction costs and information diffusion. Among macroeconomic indicators, the 10-year US Treasury yield and CPI emerge as the primary drivers, highlighting the sensitivity of gold to interest rates and inflation, whereas S&P 500 and crude oil exhibit only secondary, regime-dependent influence. In contrast, the LSTM model demonstrates a different pattern where the gold price itself overwhelmingly dominates attribution; this suggests the network implicitly encodes macroeconomic effects across temporal sequences rather than through explicit feature contributions. These complementary interpretability profiles, explicit lag-based reliance in XGBoost versus implicit temporal learning in LSTM, underpin the synergistic performance observed in the ensemble framework. TABLE III.

TOP 5 XGBOOST FEATURE IMPORTANCES

Rank

Feature

Importance

1

price_lag1

900.13

2

price_lag2

199.30

3

price_lag3

104.07

4

treasury_10y

4.29

5

cpi_lag3

2.25

E. Discussion and Implications In the findings on this study, it clearly shows that machine learning and ensemble approaches outperform conventional statistical methods for gold price forecasting. With a MAPE

This study evaluates the performance of the ARIMAX, Prophet, XGBoost, LSTM, and ensemble models of LSTM and XGBoost in predicting gold prices using financial, macroeconomic, and market sentiment indicators. Empirical results indicate that all models provide good predictive accuracy with relatively low error rates. The ensemble model performed best with a MAPE of 3.05%, followed by LSTM at 3.06% and XGBoost at 3.09%. Although the difference in MAPE values between models is relatively small, these findings indicate that combining models can improve predictive accuracy marginally but consistently. Furthermore, the results confirm that gold price dynamics are characterized by nonlinear interactions and time-lag dependence, which cannot be fully captured by linear or additive models. The superiority of the ensemble approach and the competitive performance of XGBoost and LSTM align with recent literature emphasizing the effectiveness of machine learning and hybrid methodologies in financial time series forecasting. The proposed holistic framework, which integrates multiple data sources and is supported by a structured variable selection process, enables modeling of complex patterns while maintaining interpretability through model explanation techniques. Overall, the results of this study indicate that the ensemble approach combining XGBoost and LSTM is a promising solution for developing an accurate, adaptive, and applicable gold price forecasting system for investors, financial institutions, and policy makers. Constrained hyperparameter optimization and possible signal smoothing via forward/backward filling of missing data are two of the study's drawbacks. Furthermore, even if SHAP offers insightful information, the deep learning models' interpretability is still only approximated. Future studies could investigate attention-based architecture and regime-switching models to better capture dynamic market conditions to overcome these limitations. They should also use rigorous statistical evaluation techniques like the Diebold-Mariano test to confirm predictive significance.

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:48:17 UTC from IEEE Xplore. Restrictions apply.

ACKNOWLEDGMENT We would like to express our appreciation to Daffa Farras Putra Tarigan, Dhiya Tsaltsa Muharram, Nur Anisa, and Muhammad Wildan for their contributions to this research. All parts of research until writing were conducted collaboratively. We would also like to thank Natalia Limantara as our supervisor for providing guidance, input, and support during the writing of this research. The dataset used in this research is obtainable within https://doi.org/10.5281/zenodo.18150846. REFERENCES [1]

[2]

Taneva-Angelova, G., Raychev, S., & Ilieva, G. (2025). A Framework for Gold Price Prediction Combining Classical and Intelligent Methods with Financial, Economic, and Sentiment Data Fusion. International Journal of Financial Studies, 13(2), 102. https://doi.org/10.3390/ijfs13020102. S. Sharma, M. Gupta, S. Grima, and K. Sood, “An empirical comparative analysis of the gold market dynamics of the Indian and U.S. commodity markets,” Journal of Risk and Financial Management, vol. 18, no. 10, p. 543, 2025, doi: 10.3390/jrfm18100543.

[3]

X. Xie, “Research on gold price prediction model based on CEEMDAN-XGBoost,” Academic Journal of Science and Technology, vol. 18, no. 2, pp. 88–95, 2025, doi: 10.54097/27p05m50.

[4]

V. B. Patel and V. B. Patel, “Enhancing gold price forecasting: A study on optimal model selection,” Journal of Informatics Education and Research, vol. 5, no. 3, pp. 1657–1667, 2025, doi: 10.52783/jier.v5i3.3430.

[5]

R. Kumar, J. Moolchandani, A. Shukla, S. Sahu, V. Thada and V. Chole, "Machine Learning-Based Prediction of Gold Prices Using Economic Indicators," 2024 13th International Conference on System Modeling & Advancement in Research Trends (SMART), Moradabad, India, 2024, pp. 520-524, doi: 10.1109/SMART63812.2024.10882507.

[6]

Jiao, B. (2024). Gold Prediction Based on XGBoost and OLS. Highlights in Science, Engineering and Technology, 85, 797-802. https://doi.org/10.54097/w8kg9d78.

[7]

Alfa, A. F., Prasetya, D. A., & Sugiarto. (2025). Implementasi XGBoost dan support vector regression dalam prediksi harga emas dengan Bayesian optimization. Jurnal Teknologi Informasi dan Ilmu Komputer (JTIIK),12(6), 1443–1450. https://doi.org/10.25126/jtiik.2025126.

[8]

Qiao, Ziyang. (2025). GARCH modeling and risk Measurement of gold price fluctuations combining the US dollar index, Treasury bond yields and crude oil prices: Data from the past five years. SHS Web of Conferences. 225. 02007. https://doi.org/10.1051/shsconf/202522502007.

[9]

Zangana, H. M., & Obeyd, S. R. (2024). Deep learning-based gold price prediction: A novel approach using time series analysis. Sistemasi: Jurnal Sistem Informasi,13(6), 2581–2591. https://doi.org/10.32520/stmsi.v13i6.4651.

learning-based method for forecasting gold price with respect to pandemics. SN Computer Science, 2(335), 1–10. https://doi.org/10.1007/s42979-021-00724-3. [14] D. Makala and Z. Li, ‘Prediction of gold price with ARIMA and SVM’, Journal of Physics: Conference Series, vol. 1767, no. 1, p. 012022, Feb. 2021. [15] S. R. Masud, A. Imtiaz, S. M. Hossain, and M. S. U. Miah, "A Comprehensive Approach to Gold Price Prediction Using Machine Learning and Time Series Models," in 2025 IEEE International Conference on Interdisciplinary Approaches in Technology and Management for Social Innovation (IATMSI), Gwalior, India, 2025, pp. 1–6, doi: 10.1109/IATMSI64286.2025.10984927. [16] Weng, F., Chen, Y., Wang, Z. et al. Gold price forecasting research based on an improved online extreme learning machine algorithm. J Ambient Intell Human Comput 11, 4101–4111 (2020). https://doi.org/10.1007/s12652-020-01682-z [17] Jabeur, S.B., Mefteh-Wali, S. & Viviani, JL. Forecasting gold price with the XGBoost algorithm and SHAP interaction values. Ann Oper Res 334, 679–699 (2024). https://doi.org/10.1007/s10479-021-04187w [18] Vidal, Andrés & Kristjanpoller, Werner. (2020). Gold volatility prediction using a CNN-LSTM approach. Expert Systems with Applications. 157. 113481. 10.1016/j.eswa.2020.113481. [19] Yurtsever, Mustafa. (2021). Gold Price Forecasting Using LSTM, BiLSTM and GRU. European Journal of Science and Technology. 10.31590/ejosat.959405.

[10] Potcovaru, A.-M., Nica, E., & Labudová, E. (2025). Price development of gold andthe S&P 500 index as a determinant of investment behavior: A comparative analysis. Ekonomickomanazerske spektrum, 19(1), 39–54. https://doi.org/10.26552/ems.2025.1.39-54. [11] Xie, B. (2025). Gold price forecast: A summary of the integration of economic factors and calculation methods. In Proceedings of the 2nd International Conference on Data Science and Engineering (ICDSE 2025) (pp. 360-365). SCITEPRESS – Science and Technology Publications, Lda. https://doi.org/10.5220/0013697400004670. [12] Alhebaishi, E., & Panigrahi, S. K. (2023). Is gold a safe heaven? Evidence from time series forecasting using Sarimax model. 2023 International Conference on Sustainable Islamic Business and Finance (SIBF), 136–141. https://doi.org/10.1109/SIBF60067.2023.10379916. [13] Mohtasham Khani, M., Vahidnia, S., & Abbasi, A. (2021). A deep

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:48:17 UTC from IEEE Xplore. Restrictions apply.
