2026 International Conference on Innovative Computing, Intelligent Communication and Smart Electrical Systems (ICSES) | 979-8-3195-4321-9/26/$31.00 ©2026 IEEE | DOI: 10.1109/ICSES66558.2026.11479072

Gold Price Prediction Using Machine Learning A.Vinora1, Mubeena Fatima S2, Muthumalar G2 1

Asst. Prof., Department of Information Technology, Velammal College of Engineering and Technology, Madurai, India 2 Department of Information Technology Velammal College of Engineering and Technology, Madurai, India Email id: vinora.sjit@gmail.com, mubeenafatima777@gmail.com, muthumalarg@gmail.com

machine learning models, ensemble precisely predicted gold prices.

Abstract- The model is a machine learning method of gold price forecasting through regression models. Historical gold price daily history (GLD) and financial inputs connected to it such as S&P 500 index (SPX), crude oil ETF price (USO), silver ETF price (SLV), and EUR/USD exchange rate are the inputs. Google Colab, Python, Scikit-learn, and XGBoost libraries have been utilized to build. Data preprocessing techniques included feature removal of duplicate features, feature scaling by StandardScaler, and traintest split of the data. Random Forest Regressor, XGBoost Regressor, and Polynomial Lasso Regression were the algorithms used for comparison. R²-score and Root Mean Squared Error (RMSE) were the measures of performance. Actual versuss predicted and correlation heatmaps were utilized while interpreting the results. The outcome showed that XGBoost model produced throughout compared to the others. It had an extremely good R²- score and the lowest RMSE, making its application suitable for forecasting gold prices.

learning

II.LITERATURE SURVEY Earlier studies have pointed out the versatility of XGBoost. The work of Arora, Ghosh, and Majumder [1] used this algorithm in predicting cardiac disease. Their study showed its applicability. Another work, that of Chen, Huang, and Wang [2], used this predictive model in traffic flow predictions. Then came works like that of Chen and Guestrin [3], whose contributions were system-level. In this work, they developed a parallel tree boosting structure to facilitate faster and more memory-efficient processing. This work set standards in scalable learning. Then came works like that of Chen, Tong, and Benesty [4]. In this work, they gave initial exposure to this open-source library that provides an efficient gradient boosting method. Guo [5] used this predictive model in stock predictions. He used its strong ability to handle volatility in stock series.

Keywords— XGBoost, prediction of gold price, regression analysis, financial forecasting, machine learning.

Kumar and Ghosh, [6] used XGBoost for rainfall prediction. Li, Li, and Shi, [7] presented a forecasting method for the employment of graduates, which used the concept of HMIGW feature selection along with XGBoost, establishing its effectiveness for analyzing the job market. Liu, Zhang, and Wang, [8] demonstrated the accuracy of the technique for the prediction of crop production. Lin, Li, and Liu, [9] used it for a finance-related task, stock price prediction. In reference [10], Ma presented a technique that relied upon the use of model XGBoost for the analysis of the risk of flash flood to demonstrate the applicability of the model to hydrological disaster studies.Peng, Huang, & Han presented a model for predicting the second-hand home prices in reference [11]. Patil & Bhosale presented a model that helped predict the diagnosis related to diabetes in reference [12]. This referenced work is related to the medical domain. Rana & Saha discussed the prediction of home prices using

I.INTRODUCTION Gold is always a good investment since it can safeguard against inflation and currency fluctuations. It is not easy to forecast gold prices when learning about finances since they are volatile and sensitive to worldwide market forces. Linear models of statistics cannot easily model such nonlinear interactions, and thus the results will be inaccurate. Machine learning is then an acceptable substitute for addressing such a problem. Ensemble techniques have been found to effectively deal with nonlinearity and data pattern. Among the ensemble methods, XGBoost is notable for its capacity to enhance prediction performance at the cost of negligible risk of overfitting. The model is intended to make a prediction for gold price based on a dataset where GLD (gold ETF prices) is the target variable and SPX, USO, SLV, and EUR/USD as predictors. By training and comparing different

1

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:48:33 UTC from IEEE Xplore. Restrictions apply.

XGBoost in reference [13].

enough to identify nonlinear patterns in financial time series and better than other methods for forecasting gold prices. An XG Boost regression model was to be designed for accurate gold price forecasting based on historical as well as financial market information. The task was stern, from preprocessing of data to training the model and measuring its performance. Each step was charted carefully such that prediction capability of the model could be maximized and forecasting accuracy could be attained to the maximum.

This work proved the feasibility of the technique for regression problems. Rolli discussed his analysis related to home price predication on the Zillow website in reference [14]. This work proved that it is a good basis for home predication. Sinha, Sharma, & Bansal presented a model related to performance predication for students in reference [15]. Tang and Zhao [16] combined Bayesian optimization and XGBoost to attain a detailed energy load forecasting model that is more accurate and efficient. Wang, Wang, and Wang [17] were able to apply air quality forecasting based on pollutant information by employing the nonlinear interactions of features from the model XGBoost. Zhang and Wang [18] demonstrated how to apply the model to Parkinson’s predictions. A property appraisal model enhancement by a deep model combined with XGBoost modification is demonstrated by Zhao, Chetty, and Tran [19]. Zhou, Zhang, and Yu [20] employed the model to accurately predict failures in a power grid system.

Fig.1 Suggested Methodology Flow Diagram Fig.1 illustrates the process that is suggested for the prediction of prices through XG Boost. The project began with downloading historical gold price (GLD) and economic data of SPX, USO, SLV, and currency value EUR/USD. Importing libraries that are to be used in the project and importing and pre-processing data were done. It included deletion of non-predictive attributes with GLD as target attribute, scaling of attributes, and division of data into test set and training set.

As per results of historical studies on history, historical gold (GLD) prices hitherto and underlying finance determinants, such as the S&P 500 Index (SPX), Crude Oil ETF (USO), Silver ETF (SLV), and EUR/USD foreign currency rate were employed. Regularization regression and ensemble learning algorithms talked about in the papers above were applied to the data set. Polynomial Lasso Regression, Random Forest Regressor, and XGBoost Regressor models were cross- validated and trained. Features that were non-predictive were removed, feature scaling was done through the Standard Scaler algorithm, and data were split into an 80:20 training and test set.

Exploratory Data Analysis (EDA) is performed using descriptive statistics and correlation heatmaps in order to see the relationship between the features. Three regression models, namely Random Forest Regressor, XGBoost Regressor, and Polynomial Lasso Regression, are trained and then tested.Model metrics are performed using R²-score and RMSE, and findings indicate that the highest accuracy for gold price prediction is of XGBoost.

The models were also confirmed using R²-score and Root Mean Squared Error (RMSE). As in previous proof of XGBoost robustness, experimental results verified optimal XGBoost Regressor with accuracy of around 0.98 R²-score and minimum RMSE. The findings proved that XGBoost was sufficient to detect financial time series nonlinear trends and superior to others in terms of gold price forecasting.

Problem Formulation Gold's price prediction is regarded as a supervised regression task. The objective here is to predict the price of gold, as indicated by the GLD (Gold ETF price), from a specific group of financial predictors. They include the S&P 500 Index (SPX), Crude Oil ETF (USO), Silver ETF (SLV), and the EUR/USD exchange rate. Since the gold prices are in unsteady market conditions and have nonlinear patterns, machine learning models that can sense these

III.METHODOLOGY The results concluded that XGBoost was good

2

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:48:33 UTC from IEEE Xplore. Restrictions apply.

complex patterns regularized regression and ensemble techniques have been compared in the study in order to determine the most effective technique for prediction.

Data Wrangling The dataset’s structure and the relationships among its features were aimed to be understood through Exploratory Data Analysis (EDA).A correlation heatmap showed that GLD had a strong positive correlation with SLV and moderate correlations with SPX and EUR/USD. It postulated that the prices of precious metals and stock indices played an important role in shaping the prices of gold. Descriptive statistics analysis was used to determine whether there is equality in distribution in the data regarding each of the features and to reveal any abnormalities in data. The data was also tested using correlation for consistency, and unnecessary columns were eliminated.

The price of gold has been used as the dependent variable, and the selected financial indicators as predictor variables. The issue was framed in the context of obtaining a relationship between predictors and target price to achieve good performance on new data. The interdependent and intricate connections between commodities, stock markets, and exchange rates, linear models didn't appear to be sufficient in explaining the dynamics. For this purpose, Random Forest and XGBoost models were employed to learn nonlinear dynamics and minimize the error through ensemble earning. Polynomial Lasso Regression was employed to experiment with the performance of a simple linear model compared to ensemble methods. The whole setup was such that a sequence of market signals would be aggregated to form accurate and consistent gold price predictions. Upkeep of integrity of the specifications.

Only relevant numerical features were kept, making the dataset compact, organized, and efficient for model training. Model Development Three machine learning algorithms were utilized in an attempt to identify how well they predict the price of gold. Random Forest Regressor: Several decision trees were merged through bootstrapping. It is a good baseline model as it minimizes variance and can detect non-linear relationships. XGBoost Regressor: The gradient boosting algorithm is a precise and effective algorithm.

Data Preprocessing The data were also checked for missing and incomplete values and none were found. Irrelevant features were dropped to hold maximum predictive power. Date feature was dropped since it was irrelevant for prediction. GLD was transformed into the target feature, and SPX, USO, SLV, and EUR/USD were kept as input features.

Decision trees were constructed one by one incrementally, improving the error of the preceding tree. Its capacity to manage non-linear data, interaction between features, and unbalanced sets made it an appropriate choice for financial prediction work.

Features were normalized to consider differences in scale. Standard Scaler algorithm was utilized, which applies Z-score normalization as realized in (1). z = (x - μ) / σ

Polynomial Lasso Regression: Polynomial feature was added to linear regression model with L1 regularization. The method was utilized to observe how the regularized regression method worked compared to ensemble methods, particularly in order to avoid overfitting. Training set scaled was utilized to train all the models and test set was utilized for testing. It had compared the performance of the models through R², model explained variance, and Root Mean Squared Error (RMSE), average prediction error. The XGBoost Regressor was superior to the two other models with maximum R² and minimum RMSE.

(1)

Here, μ and σ are the mean and the standard deviation of the feature. The mapping allowed for normalization of all the features to unit variance and zero mean so that scale dominance during model building was avoided. The data set was divided into a test set and a training set according to the hold-out validation scheme. 80:20 was used as the division and 80% of the data were used for training and 20% for testing. The technique provided a quantitative estimate of model performance on out-of-sample data.

3

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:48:33 UTC from IEEE Xplore. Restrictions apply.

inverse relationships.

Model Explainability To verify the results, visualizations were used to graphically display actual and predicted values and correlation among features. In Actual vs. Predicted, it was clear that the XGBoost model prediction showed a very high correlation with actual gold price movement and thus verified that it can recognize underlying market movement and non- linear trends. Although there were some minor fluctuations when very steep movements were found, general movement was identified correctly.

All the diagonal ones are 1, which signify perfect self- correlation of all variables. The shade of color in each cell indicates the strength and direction of correlation.

It also employed correlation heatmap to display correlations with input features and target variable. It had maximum correlation with GLD and SLV, and then medium correlations with EUR/USD and SPX, and minimum correlation with USO. This result was utilized to ensure that selected features were making useful contributions to the prediction task. The explainability mechanisms, together, ensured that the models not only made correct predictions but also in line with financial theory and thus ensuring interpretability and reliability in making decisions in the future.

Fig.2 Correlation Matrix Heatmap The heatmap offers useful insights into the linear relationships among features. It helps in selecting non- redundant and informative variables, which improves the performance and clarity of the predictive model.

Model Deployment The XGBoost model was trained and validated, it was saved in a serialized format using Joblib and stored as a .pkl file. The process makes it possible to reuse the model without retraining, which is efficient for practical applications. The need to repeat the entire training process whenever predictions are required was eliminated by saving the trained model. The trained model can be easily integrated into financial forecasting boards or decision-support systems. For use, users can enter new values of data for SPX, USO, SLV, and EUR/USD, and the model will produce gold price predictions in real time. The method works and is useful in practice to investors, analysts, and organizations that need timely and accurate information about gold price trends.

Fig.3 Comparison of Actual vs Predicted Gold Prices Using XG Boost Figure 3 displays a line graph comparing actual gold prices (blue) with predicted prices from the XGBoost regression model (red) based on test dataset samples. X-coordinate represents the index number for the test data, whereas the y-coordinate shows the value for gold in dollars. It is clear that both are moving along the trend correctly without any irregularity, either in the higher range or in the lower range. Both data points were tracking all patterns rightly for different aspects in the finance sector, including the price for gold.

IV.RESULTS Figure 2 indicates the heatmap of the feature correlation matrix of the dataset used in the gold price forecasting model. In every cell of the matrix is the Pearson correlation coefficient of two variables between -1 and +1. Positive values describe direct relationships, whereas negative values describe

4

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:48:33 UTC from IEEE Xplore. Restrictions apply.

Parameter / Metric F1-Score True Positive (TP) True Negative (TN) False Positive (FP) False Negative (FN) Model Parameter s/ Hyperpara m eters

Fig.4 Confusion Matrix Apart from measuring the closeness of the estimated price to the actual price, for measuring the efficiency of the XGBoost method for searching for the rise or fall in the value of Gold, the testing procedure for the method has been followed. In the process for dealing with the value data, the value data has been categorized under two major categories: 1. Up (1): when the price went up from the most recent value. 2. Down (0): when the price went down compared to the prior value.

0.989

Lasso Regression 0.960

0.0021

0.0010

0.0025

0.950 0.947 0.952

0.964 0.964 0.964

0.920 0.915 0.921

216

206

226

226

220

12

8

15

11

8

14

Default parameters

PolynomialFeat ures(d egree=2), Lasso(alpha=0. 1)

n_estimators = 100, random_sta te =42

The scale values were scaled down in order to avoid overlap, and the true numerical values were labeled for identification. From the graph, it was observed that the XGBoost model consistently achieved superior results compared to Random Forest and Lasso Regression. Higher predictive scores and lower error rates demonstrated by XGBoost confirmed its effectiveness as the best-performing algorithm for gold price prediction using the given dataset.

Table1. Comparison Table XGBoost

216

Hyperparameter optimization of Random Forest with n_estimators=100 and random_state=42 and Lasso Regression with Polynomial Features degree 2 and Lasso with regularization and alpha=0.1. XGBoost also was tried with default parameters, but it performed the best, which speaks volumes for its own efficiency and potentiality in financial time series forecasting.

From Figure 4, the observation is evident that improved performance on all the metrics was observed by XGBoost compared to Random Forest and Lasso Regression. It had the highest R² value of 0.989 and highest mean squared error (MSE) value of 0.0010, indicating improved predictive accuracy. In addition, XGBoost also shared exactly the same precision, recall, and F1-score values (all 0.964), representing consistency in its positive class and negative class predictions. Random Forest 0.970

0.964

Lasso Regression 0.918

XGBoost

Improved performance with R²=0.970 and MSE=0.0021 was demonstrated by Random Forest. Its % FP=12 and % FN=11 were, however, somewhat higher than XGBoost's. Poorer relative predictive precision was demonstrated by Lasso Regression, although simpler to deploy and enhanced using polynomial features. (R²=0.960) and higher error values (MSE=0.0025), which indicated worse modeling.

It provides a more practical view of performance because, for investors or analysts, knowing if the price will go up or down is often more useful than knowing the exact value.

Parameter / Metric R² Score Mean Squared Error (MSE) Accuracy Precision Recall

Random Forest 0.949

5

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:48:33 UTC from IEEE Xplore. Restrictions apply.

The analysis of the importance of the predicted features showed that the Silver ETF (SLV) and S&P 500 Index (SPX) had the greatest influence on the prediction of prices for the GLD, followed by the EUR/USD exchange rate and the USO ETF. This is consistent with financial reality because gold trends are often influenced by stock market indices, currency movements, and commodity price variations. Despite its high level of accuracy, its predictions varied slightly during times of high prices variability. Market shocks that are outside its data set led to such variability. The trend of the prediction graph was consistent was highly aligned with the actual movement of prices, thus ensuring that the efficiency of this approach is valid. In conclusion, the XGBoost method is more accurate, scalable, and easily implementable in the process of predicting gold prices. The results have ensured that valid predictions can be made only when appropriate preprocessing and features have been used.

Fig.5 Comparison Matrix From the Figure 4 & 5 the performance of the models was analyzed using a normalized line graph in which R² Score, Mean Squared Error (MSE), Accuracy, Precision, Recall, F1- Score, True Positives (TP), True Negatives (TN), False Positives (FP), and False Negatives (FN) were represented.

This model has high viability when it comes to predictions and decision-making in finance due to its predictive accuracy of approximately 98%.

REFERENCES [1].

N. Arora, R. Ghosh, and S. Majumder, “Heart disease prediction using XGBoost algorithm,” in Proc. 2021 Int. Conf. Artificial Intelligence and Smart Systems (ICAIS), 2021, pp. 122–127. [2]. J. Chen, H. Huang, and X. Wang, “Traffic flow prediction using XGBoost,” in Proc. 2020 IEEE Int. Conf. Smart Internet of Things (SmartIoT), Beijing, China, 2020, pp. 113–118. [3]. T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD ’16), 2016, pp. 785–794. [4]. T. Chen, H. Tong, and M. Benesty, “xgboost: Extreme gradient boosting,” 2016. [Online]. Available: https://github.com/dmlc/xgboost [5]. C. D. Guo, “Research on stock forecasting based on XGBoost model,” M.S. thesis, Yanbian University, 2021. [6]. A. Kumar and S. Ghosh, “XGBoost model for rainfall prediction,” in Proc. 2021 IEEE Int. Conf. Sustainable Energy and Future Electric Transportation (SEFET), 2021, pp. 1–5. [7]. Q. Li, Y. Sun, Y. Jiao, C. Gao, and M. Wang, “Graduates employment forecasting method based on HMIGW feature selection and XGBoost,” Computer Systems & Applications, vol. 28, no. 06, pp. 203–208, 2019. [8]. K. Liu, Z. Zhang, and L. Wang, “Crop yield prediction based on XGBoost,” in Proc. 2019 Int. Conf. Artificial Intelligence and Big Data (ICAIBD), 2019, pp. 77–81. [9]. H. Lin, X. Li, and Y. Liu, “XGBoost algorithm-based stock price prediction,” in Proc. 2019 IEEE Int. Conf. Artificial Intelligence and Education (ICAIE), 2019, pp. 471–475. [10]. M. Ma, “XGBoost-based method for flash flood risk assessment,” J. Hydrology, vol. 603, 2021, Art. no. 126382. [11]. Z. Peng, Q. Huang, and Y. Han, “Model research on forecast of second- hand house price in Chengdu based on XGBoost algorithm,” in 2019 IEEE 11th Int. Conf. Advanced Infocomm Technology (ICAIT), 2019, pp. 168–172. [12]. P. S. Patil and V. B. Bhosale, “XGBoost-based prediction model for diabetes diagnosis,” in Proc. 2020 Int. Conf. Emerging Trends in Information Technology and Engineering (ic-ETITE),

Fig.6 Model performance comparison Figure 6 shows that XGBoost provides the best fit for our data (R² = 0.989). It clearly outperforms Random Forest (R² = 0.970) and Lasso Regression (R² = 0.960). It indicates that XGBoost captures the underlying patterns in the dataset more effectively, leading to more accurate and reliable predictions for the task. The XGBoost-based gold price prediction model performed well on the dataset. After evaluation, a high R²-score of approximately 0.98 is observed, which is a sign of satisfactorily explaining a large variation of gold prices through the regression process. At the same time, a lower value of Root Mean Squared Error confirms that the predicted output is close to the actual value, as there is effective pattern identification and extraction of gold prices from the data.

6

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:48:33 UTC from IEEE Xplore. Restrictions apply.

2020, pp. 1–5. [13]. M. S. Rana and S. Saha, “House price prediction using XGBoost,” in Proc. 2020 IEEE Students Conf. Engineering and Systems (SCES), 2020, pp. 1–6. [14]. C. S. Rolli, “Zillow home value prediction using XGBoost,” M.S. thesis, California State University San Marcos, 2019. [15]. A. Sinha, R. Sharma, and K. Bansal, “XGBoost-based student performance prediction model,” in Proc. 2021 Int. Conf. Computing, Communication, and Intelligent Systems (ICCCIS), 2021, pp. 112– 117. [16]. Y. Tang and L. Zhao, “Short-term load forecasting using XGBoost and Bayesian optimization,” in Proc. 2020 Int. Conf. Smart Energy Systems and Technologies (SEST), 2020, pp. 1– 6.

[17]. L. Wang, S. Wang, and D. Wang, “An XGBoost-based model for air quality prediction,” IEEE Access, vol. 7, pp. 150058 150068, 2019. [18]. Y. Zhang and X. Wang, “Prediction of Parkinson’s disease using XGBoost algorithm,” Front. Aging Neurosci., vol. 13, 2021. doi: 10.3389/fnagi.2021.696150. [19]. Y. Zhao, G. Chetty, and D. Tran, “Deep learning with XGBoost for real estate appraisal,” in IEEE Symp. Series on Computational Intelligence (SSCI), Xiamen, China, 2019,pp. 234 239. [20]. B. Zhou, J. Zhang, and H. Yu, “XGBoost-based failure prediction of power grid components,” IEEE Access, vol. 8,pp. 120827– 120836,2020.

7

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:48:33 UTC from IEEE Xplore. Restrictions apply.
