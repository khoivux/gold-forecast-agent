Binary Classification for Next-Day Gold Price Movements Using Machine Learning 2026 International Conference on Smart Computing, IoT, and Machine Learning (SIML) | 979-8-3315-5223-7/26/$31.00 ©2026 IEEE | DOI: 10.1109/SIML69834.2026.11621237

1st Charles Chrisstianto

Automotive and Robotics Program Computer Engineering Department BINUS ASO School of Engineering Bina Nusantara University Jakarta, Indonesia 11480 charles.chrisstianto@binus.ac.id

2nd Joel Matthew Setiyanto Automotive and Robotics Program Computer Engineering Department BINUS ASO School of Engineering Bina Nusantara University Jakarta, Indonesia 11480 joel.setiyanto@binus.ac.id

4th Mikail Rifki Ainurrafik

Automotive and Robotics Program Computer Engineering Department BINUS ASO School of Engineering Bina Nusantara University Jakarta, Indonesia 11480 mikail.ainurrafik@binus.ac.id Abstract— Gold price movements are strongly influenced by macroeconomic conditions and market sentiment, making short-term price direction prediction a challenging yet valuable task for investors. Instead of forecasting exact price values, this study focuses on predicting the direction of next-day gold price movements using supervised machine learning techniques. Daily gold price data from Indonesia are transformed through feature engineering into log-return, moving average ratio, and short-term volatility indicators to capture price dynamics, trend behavior, and market variability. A threshold-based labeling strategy is applied to filter insignificant price fluctuations and improve class clarity. Three classification models—Naïve Bayes, Logistic Regression, and Support Vector Machine—are evaluated under multiple parameter configurations. Model performance is assessed using accuracy, F1-score, Matthews Correlation Coefficient, and ROC AUC to provide a balanced evaluation. Experimental results indicate that Logistic Regression achieves the best overall performance, followed by Support Vector Machine, while Naïve Bayes serves as a baseline with limited effectiveness due to its independence assumptions. The findings demonstrate that direction-based gold price prediction using engineered technical features and supervised learning provides interpretable and practical insights for shortterm investment decision-making. Keywords— Gold price, machine learning, price direction classification, Logistic Regression, Support Vector Machine, Naïve Bayes

I. INTRODUCTION Gold has long been regarded as a strategically important investment asset, consistently acting as a safeguard against economic instability and serving as a cornerstone of national financial security. In Indonesia, its relevance continues to grow as individual investors, financial institutions, and the broader commodities sector increasingly rely on gold due to its accessibility, cultural significance, and resilience during periods of market turbulence. When economic conditions shift, gold prices respond rapidly, influenced by factors such as currency fluctuations, geopolitical developments, inflation trends, and global market sentiment. For instance, rising inflation or depreciation of the Indonesian rupiah often leads to increased demand for gold, resulting in notable price surges. Conversely, during periods of global market recovery or strengthened economic performance, gold prices tend to

3rd Rizqy Usamah Sjarif Automotive and Robotics Program Computer Engineering Department BINUS ASO School of Engineering Bina Nusantara University Jakarta, Indonesia 11480 rizqy.sjarif@binus.ac.id

5th Syarifah Diana Permai Statistics Department School of Computer Science Bina Nusantara University Jakarta, Indonesia 11480 syarifah.permai@binus.ac.id

decline as investors reallocate their portfolios toward higheryield assets. As a result, the ability to accurately forecast gold price movements is critical. This continuing need for precise and reliable forecasting underscores the importance of developing robust analytical models capable of mitigating risk and enhancing the overall effectiveness of investment strategies. In prior studies, various time-series forecasting models, including ARIMA, GARCH, and various LSTM architectures, have been applied to model gold price behavior [1], [2], [3]. These methods effectively capture temporal patterns and continuous price variations, they primarily focus on regression-based outputs, offering limited support for investors who require clear directional insights rather than precise numerical estimates. Existing research has been established to show that machine learning models such as SVM and ANN often outperform traditional ARIMA approaches in financial forecasting [4], and that LSTM models can learn complex nonlinear patterns within historical data [5]. However, most existing research continues to focus on price estimation instead of classifying upward or downward movements, leaving a significant gap for risksensitive investors who depend on accurate trend forecasts to guide decision-making. This limitation highlights the need for analytical models that not only capture historical behavior effectively but also provide actionable movement predictions to support investment strategies and reduce financial uncertainty. This research aims a data-driven framework that classifies the directional movement of gold prices using Logistic Regression, Naïve Bayes, and Support Vector Machine models. Instead of predicting exact numerical values, the approach focuses on determining whether prices will rise or fall, providing clearer and more practical for Indonesian investors. The models are evaluated using classification metrics, including Accuracy, F1-score, Matthews Correlation Coefficient (MCC), and Receiver Operating Characteristic Area Under the Curve (ROC AUC), to ensure a comprehensive and balanced performance assessment. By offering interpretable movement-based forecasts, the proposed method aims to strengthen investment decisions, reduce financial uncertainty, and support more effective strategic planning in Indonesia’s evolving gold market.

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:47:46 UTC from IEEE Xplore. Restrictions apply.

II. LITERATURE REVIEW A. Feature Engineering Feature engineering is a fundamental step in financial time-series modeling, as raw asset prices are inherently nonstationary and unsuitable for direct use in predictive models. To overcome this limitation, price series are commonly transformed into return-based representations that stabilize variance and improve statistical properties. Prior studies emphasize that returns provide a more appropriate basis for modeling financial movements because they represent relative price changes and are more consistent with the assumptions of statistical learning methods [6]. As a result, return-based features have become a standard input in machine learning applications for financial prediction. Among various return formulations, logarithmic returns are widely adopted due to their additive property over time and improved numerical stability compared to simple returns. Log returns provide a close approximation to continuously compounded returns and are particularly effective in capturing daily price dynamics on a normalized scale [6]. This transformation reduces the impact of extreme price levels and enables learning algorithms to focus on relative movements rather than absolute price magnitudes, making log-return a suitable primary representation for directional price classification tasks. In addition to return-based features, trend and volatility indicators are frequently incorporated to capture broader market behavior. Moving-average-based features are commonly used to filter short-term noise and extract underlying trend information from financial time series [7]. Ratios between short-term and medium-term moving averages offer a compact representation of trend strength while mitigating redundancy caused by high correlation among multiple moving average features. Furthermore, rolling volatility measures reflect time-varying market uncertainty, which is a key characteristic of financial returns and an important factor in price movement prediction [7]. Together, return, trend, and volatility features form a complementary feature set that captures price dynamics, trend persistence, and risk characteristics. B. Logistic Regression Logistic Regression (LR) is a supervised classification method that models the relationship between a set of input features and a binary target variable by estimating class membership probabilities. Unlike linear regression, Logistic Regression applies a logistic (sigmoid) function to constrain the model output to the interval [0, 1], enabling probabilistic interpretation of classification outcomes. This formulation makes LR particularly suitable for binary decision problems, including financial market direction prediction [8]. Given an input feature vector 𝑥 = [𝑥1 , 𝑥2 , … , 𝑥𝑚 ] , the probability of the positive class is expressed as (1): 1

𝑃(𝑦 = 1 ∣ 𝒙) =

𝑖=1 𝑚 −(𝛽0 + ∑ 𝛽𝑖 𝑥𝑖 )

(1)

1+𝑒

Where 𝛽0 denotes the bias term and 𝛽𝑖 represents the coefficient associated with each input feature. Model parameters are estimated using Maximum Likelihood Estimation (MLE), which optimizes the likelihood of

observing the given labels under the assumed logistic model. The convex nature of the loss function ensures stable convergence during training [9]. From a decision geometry perspective, Logistic Regression constructs a linear separating boundary in the feature space. Although the boundary itself is linear, the use of transformed features—such as logarithmic returns, moving average ratios, and volatility measures—allows the model to capture more complex relationships between input variables and price direction. As a result, LR can perform effectively in time-series classification tasks when appropriate feature engineering is applied [10]. An important characteristic of Logistic Regression is its interpretability. Each learned coefficient directly reflects the influence of the corresponding feature on the probability of upward price movement. Positive coefficients indicate an increased likelihood of an upward movement, while negative coefficients indicate the opposite. This transparency makes Logistic Regression particularly valuable in financial applications, where understanding feature contributions is as important as predictive performance [8], [10]. C. Naive Bayes Naive Bayes (NB) is a probabilistic classification method based on Bayes’ theorem, which estimates the posterior probability of a class given an observed feature vector. The model assumes conditional independence among features, allowing efficient probability estimation and low computational complexity [11]. Due to its simplicity and robustness, Naive Bayes is frequently employed as a baseline classifier in machine learning studies, particularly for evaluating the discriminative capability of engineered features [12]. The classification decision in Naive Bayes is obtained by maximizing the posterior probability 𝑃(𝑦 ∣ 𝑥) , which is defined as (2): 𝑃(𝑦 ∣ 𝑥) =

𝑃(𝑥∣𝑦)𝑃(𝑦) 𝑃(𝑥)

(2)

Where y denotes the class label and 𝑥= {𝑥1 , 𝑥2 , … , 𝑥𝑛 } represents the feature vector. Under the conditional independence assumption, the likelihood term can be factorized as (3): 𝑖=1 𝑛

𝑃(𝑥 ∣ 𝑦) = ∏ 𝑃(𝑥𝑖 ∣ 𝑦)

(3)

This formulation significantly reduces model complexity and enables efficient parameter estimation from training data [11]. For continuous-valued features, Gaussian Naive Bayes is commonly adopted, where each feature is modeled using a Gaussian probability density function conditioned on the class label. Ding et al. demonstrated that Gaussian Naive Bayes effectively captures probabilistic patterns in continuous monitoring features by estimating class-specific means and variances [13]. In this study, the engineered features— including log-return, moving average ratios, and volatility measures—are continuous and have undergone transformation, making them suitable for Gaussian distribution modeling. Although the independence assumption may not strictly hold in real-world datasets, prior studies indicate that Naive

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:47:46 UTC from IEEE Xplore. Restrictions apply.

Bayes can still achieve competitive performance when correlated features are transformed or summarized into representative variables [14]. Therefore, Gaussian Naive Bayes is employed in this work as a baseline probabilistic model to assess the effectiveness of the proposed feature set and to provide a reference for comparison with more advanced classification methods. D. Support Vector Machine Support Vector Machine (SVM) is a machine learning method that maps non-linear training data into a higherdimensional feature space using a kernel function. SVM is designed to classify data efficiently with high accuracy. In this system, all types of instructions that have undergone MFCC processing are represented as cepstral coefficient matrices and input into the SVM model. In this system, all types of instructions that have undergone MFCC processing are represented. The classification process begins by finding the optimal hyperplane that separates different classes. The hyperplane is defined by (4) [15]: 𝑤⋅𝑥+𝑏 =0

(4)

Where w is the weight vector, x the input vector, and b the bias term. This function determines which side of the hyperplane the input belongs to. SVM selects the hyperplane that maximizes the margin between the two nearest data points from different classes. If such a hyperplane exists, the data is linearly separable, and this is referred to as a hard margin. Fig. 1 illustrates a hyperplane with margin boundaries defined by the nearest data points, known as support vectors.

Fig. 1. SVM with Linearly Separable Data

Support vectors are essential to SVM as the location and orientation of the hyperplane are determined by these vectors [16]. Vectors that lie far from the decision boundary have minimal impact and are not stored in the final model. The classification of new data is determined by the similarity between the test vector and these support vectors using (5) [17]: 𝑦 = 𝑠𝑖𝑔𝑛 ∑𝑖∈𝑠𝑣 𝛼𝑖 𝑦𝑖 (𝑥𝑖𝑇 ⋅ 𝑥) + 𝑏

(5)

Here, y is the predicted class label, αi is the Lagrange multiplier, yi is the label of support vector xi , and the dot product measures similarity between the test input and the support vector. For the application of the dataset present in this system, the data is not linearly separable. Fig. 1 shows a linear hyperplane that misclassifies some samples. Non-linearly separable data is when a dataset is unable to be separated to two classes perfectly. To address this, SVM increases the feature space dimensionality by applying a kernel function, allowing a linear hyperplane in the transformed space to separate data that appears non-linear in two dimensions. The multidimensional weight vector is defined as (6) [17]: 𝑤 = ∑𝑁 𝑖 𝛼𝑖 𝑦𝑖 𝑥𝑖

(6)

The formula defines w as the weight vector of the multidimensional hyperplane, αi as the Lagrange multiplier, yi as the class label of the training sample, and xi as the corresponding input vector. By increasing the dimensionality of the feature space, SVM constructs a hyperplane that remains linear in the higher-dimensional space, even if the separation appears nonlinear in the original 2D space. This dimensional transformation significantly enhances the classification capability of the SVM model. E. F1 Score The F1-score is a widely used performance metric for binary classification tasks, particularly when the positive class is of primary interest. It is defined as the harmonic mean of precision and recall, thereby balancing the trade-off between false positives and false negatives. While the F1-score is effective in emphasizing correct identification of the positive class, it does not incorporate true negative predictions into its formulation. As a result, models with substantially different behaviors on the negative class may yield similar F1-score values. This limitation makes the F1-score less informative when class distributions are imbalanced or when both classes are equally important for evaluation [18], [19]. F. Receiver Operating Characteristic Area Under the Curve (ROC AUC) The Receiver Operating Characteristic Area Under the Curve (ROC AUC) measures the ability of a classifier to distinguish between classes across all possible decision thresholds. By evaluating the trade-off between true positive rate and false positive rate, ROC AUC provides a thresholdindependent assessment of model discrimination. However, prior studies have shown that ROC AUC can produce overly optimistic evaluations in imbalanced datasets, as it does not directly reflect the actual distribution of prediction errors. Consequently, classifiers with significantly different confusion matrices may achieve similar ROC AUC values, limiting its effectiveness as a standalone metric for practical decision-making [18], [20]. G. Matthews Correlation Coefficient (MCC) The Matthews Correlation Coefficient (MCC) is a comprehensive evaluation metric that accounts for all four elements of the confusion matrix: true positives, true negatives, false positives, and false negatives. MCC yields a single correlation-based score that reflects the overall quality of binary classifications, ranging from −1 (total disagreement) to +1 (perfect prediction). Unlike F1-score and ROC AUC, MCC remains robust under class imbalance and provides a more balanced assessment of classifier performance. Due to its ability to capture the full structure of prediction outcomes, MCC has been shown to outperform traditional metrics and is increasingly recommended as a reliable standard for evaluating binary classification models [19], [20]. III. DATA The dataset used in this study was obtained from Logam Mulia, an official precious metal information platform in Indonesia, which provides daily gold price data [21]. The dataset spans the period from February 1, 2010, to November 14, 2025. The data were divided into training and testing sets using an 80:20 split, where data from February 1, 2010, to April 28, 2023 were used for model training, and the

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:47:46 UTC from IEEE Xplore. Restrictions apply.

remaining data were reserved for testing. The data split was performed chronologically to preserve temporal order and prevent information leakage during model evaluation. IV. MACHINE LEARNING METHODS This study employs three supervised machine learning models—Naive Bayes (NB), Logistic Regression (LR), and Support Vector Machine (SVM)—to perform binary classification of next-day gold price movements. Naive Bayes is used as a baseline probabilistic classifier, Logistic Regression serves as an interpretable linear model, and SVM is applied to capture potential non-linear patterns in the data. A. Importing Dataset and Libraries At the initial stage, this study begins with loading the dataset and preparing the machine learning environment. The daily gold price dataset is loaded from a CSV file and sorted chronologically by date to ensure temporal consistency before further analysis is conducted. All modeling and evaluation processes are carried out using the scikit-learn library, which provides an integrated framework for data preprocessing, model training, and performance evaluation. In this study, scikit-learn is utilized to implement Logistic Regression, Naive Bayes, and Support Vector Machine classification models, as well as to compute relevant evaluation metrics for assessing the performance of gold price movement classification. B. Feature Engineering and Target Definition Raw gold price data are transformed into a set of informative features that capture price dynamics, trend behavior, and market volatility. Instead of using raw price values, several feature engineering techniques are applied to improve the statistical properties of the data and enhance model learning. The primary feature used in this study is the logarithmic return, which represents the relative price change between consecutive days and is defined as (7): 𝑟𝑡 = 𝑙𝑛 (

𝑃𝑡 𝑃𝑡−1

)

In this research, volatility features are computed using 5day and 10-day windows to capture short-term variability. Based on the feature engineering process and subsequent feature selection, the final feature set used for model training consists of four variables: log_return, ma_ratio_5_20, volatility_5, and volatility_10. The target variable is defined as the directional movement of gold price on the next day. The percentage price change is computed as (11): 𝛥𝑃𝑡 =

𝑃𝑡+1 −𝑃𝑡 𝑃𝑡

(11)

A threshold-based labeling strategy is applied to filter insignificant price fluctuations and reduce noise. The classification target is defined as (12): 𝑦𝑡 = {

1, 𝛥𝑃𝑡 > 0.003 0, 𝛥𝑃𝑡 < −0.003

(12)

Where a threshold of 0.3% is selected based on preliminary experiments. Observations with price changes within the threshold range are considered insignificant and excluded from the dataset. This feature engineering and labeling strategy ensures that the model focuses on meaningful price movements while reducing the influence of noise, thereby improving classification clarity and model robustness. C. Data Preparation and Exploratory Data Analysis (EDA) The data obtained from the feature engineering process and subsequent labeling are used as inputs for the machine learning stage. Each sample is classified into two classes, namely upward price movement (Up) labeled as 1 and downward price movement (Down) labeled as 0, according to the predefined target definition. Prior to model training, Exploratory Data Analysis (EDA) and data preparation are conducted to gain an initial understanding of the dataset characteristics, ensure data quality, and identify patterns and relationships among features that may influence the performance of the classification models.

(7)

Where Pt denotes the gold price at time t. Logarithmic returns are widely used in financial modeling due to their stability and additive properties over time. To capture trend behavior, moving averages are computed over different time windows. The moving average over a window of length n is defined as (8): 1

𝑀𝐴𝑛 (𝑡) = ∑𝑛−1 𝑖=0 𝑃𝑡−𝑖 𝑛

(8)

Rather than using individual moving averages, this study employs a ratio between short-term and long-term moving averages to represent trend strength (9): 𝑀𝐴_𝑟𝑎𝑡𝑖𝑜5,20 (𝑡) =

𝑀𝐴5 (𝑡) 𝑀𝐴20 (𝑡)

(9)

To capture market uncertainty, rolling volatility is calculated based on the standard deviation of returns over a window of size n, defined as (10): 1

(𝑟 − 𝑟̄𝑛 )2 𝜎𝑛 (𝑡) = √ ∑𝑛−1 𝑛 𝑖=0 𝑡−𝑖

(10)

Fig. 2. Up and Down Class Distribution

To further examine the effect of the threshold-based target definition, Fig. 2 illustrates the class distribution before and after threshold filtering. Prior to filtering, the dataset consists of 1,923 upward and 1,840 downward samples. After applying a 0.3% movement threshold, the number of samples is reduced to 1,320 upward and 1,181 downward observations. Overall, 1,262 samples are removed, corresponding to a retention ratio of 66.46%. Although the total number of samples decreases, the class distribution remains relatively balanced, indicating that the threshold filtering effectively removes insignificant price fluctuations without introducing class imbalance. Fig. 3 presents the correlation heatmap of the engineered features and the target variable. The features include daily log returns (log_return), moving averages computed over 5, 10, and 20 days (MA_5, MA_10, and MA_20), the ratio between

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:47:46 UTC from IEEE Xplore. Restrictions apply.

short and long-term moving averages (MA_5/MA_20), and rolling volatility measures calculated using 5-day and 10-day windows (volatility_5 and volatility_10). These features are designed to capture price momentum, trend characteristics, and short-term market variability. The heatmap illustrates the degree of linear correlation among features and with the target variable, providing an initial indication of potential multicollinearity and feature relevance prior to model training.

interpretability, and retain relevant information prior to the machine learning training process.

Fig. 5. Boxplots per Feature Grouped by Target Up

Fig. 3. Feature Correlation Heatmap

Based on the results of the Exploratory Data Analysis (EDA), the machine learning models in this study utilize four primary features, namely log_return, ma_ratio_5_20, volatility_5, and volatility_10. The feature selection is guided by an analysis of statistical significance and inter-feature relationships with respect to the target variable, as illustrated in Fig. 4. The p-value heatmap visualization provides an initial assessment of feature relevance and potential redundancy prior to the model training stage.

Fig. 4. P-Value Heatmap Between Features and Target Up

The analysis indicates that return-based features exhibit strong statistical significance with respect to the target variable. Among the evaluated return features, log_return is selected as the primary representation due to its ability to capture daily price changes in a more stable and consistent manner compared to raw returns computed over different time horizons. In contrast, moving average features demonstrate relatively low statistical significance with daily returns and exhibit high inter-feature correlation, which may lead to information redundancy if used simultaneously. To preserve trend-related information while controlling feature complexity, the ma_ratio_5_20 feature is employed to represent the relationship between short-term and mediumterm trends. Furthermore, volatility_5 and volatility_10 are included to capture short-term market variability across different temporal windows. Overall, this subset of features is selected to reduce redundancy, enhance model

Fig. 5 illustrates the distributional characteristics of the selected features when grouped by the target classes. The log_return feature exhibits a clear shift in median values between the Up and Down classes, indicating its strong capability in distinguishing the direction of next-day price movements. This separation reflects the direct relationship between return-based features and price direction, supporting the use of log-return as a primary representation of daily price changes in the classification task. For the trend-related feature ma_ratio_5_20, the Up class tends to show slightly higher median values compared to the Down class, suggesting that upward price movements are more likely when short-term trends exceed medium-term trends. Although some overlap remains, this feature provides complementary trend information beyond return-based measures. In addition, the volatility-based features, volatility_5 and volatility_10, display wider dispersion and a higher presence of extreme values in the Up class, indicating increased market variability during significant price movements. Overall, the observed distributional differences across classes further justify the inclusion of these features in the subsequent machine learning models. D. Model 1: Naive Bayes The Naive Bayes (NB) classifier is first employed as a baseline probabilistic model for predicting the direction of next-day gold price movement. NB is selected due to its simplicity, computational efficiency, and robustness when applied to limited feature sets. Despite its assumption of conditional independence among features, the model provides a useful reference for evaluating the effectiveness of the engineered features and serves as a benchmark for comparison with more complex classification models. In this research, the Gaussian Naive Bayes variant is adopted, as the engineered features undergo transformation during the feature engineering stage. The resulting features— including log-return, moving average ratios, and volatility measures—are continuous-valued variables that can be reasonably approximated by Gaussian distributions after transformation and scaling. Accordingly, Gaussian Naive Bayes is employed to model the class-conditional likelihood of each feature, enabling the capture of probabilistic patterns in the transformed feature space while maintaining computational efficiency. Compared to more complex classification models, the Naive Bayes (NB) classifier requires only a limited degree of parameter adjustment, as its predictive behavior is primarily

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:47:46 UTC from IEEE Xplore. Restrictions apply.

governed by its probabilistic formulation. In this study, several parameter configurations are evaluated, mainly related to feature transformation and numerical stability, including output distribution, number of quantiles, and variance smoothing. These configurations are explored to examine the sensitivity and robustness of the Gaussian Naive Bayes model under different transformation settings, rather than to perform extensive hyperparameter optimization. TABLE I.

NAÏVE BAYES PARAMETER TUNING RESULTS Parameters and Accuracy

No Output N distriquantiles bution

Var smoothing

Acc

F1

Mcc

ROC AUC

1

500

10-9

0.469

0.491

0.543

-0.028826

500

10-9

0.464

0.477

0.526

-0.05389

1000

10-8

0.468

0.495

0.543

-0.017956

normal

3

Uniform Normal

4

normal

100

10-7

0.468

0.483

0.538

-0.046495

5

Uniform

1000

10-6

0.464

0.477

0.526

-0.05389

2

Note: Output distribution specifies the target distribution of the feature transformation; N quantiles denotes the number of quantiles used in the transformation; var smoothing is a numerical stability parameter in Gaussian Naive Bayes; Acc represents classification accuracy.

As summarized in Table I, the experimental results indicate that variations in these parameters lead to relatively modest differences in performance across evaluation metrics. Among the evaluated configurations, the best performance is achieved under the setting with an output distribution of 0.495, 0.543 quantiles, and variance smoothing of −0.017956, which yields the highest F1-score of 0.495. This result suggests that the selected configuration provides a balanced trade-off between precision and recall, while overall performance stability across configurations confirms the suitability of Naive Bayes as a baseline probabilistic model. E. Model 2: Logistic Regression The second model is Logistic Regression (LR), which is employed as a linear discriminative model to capture the relationship between the engineered features and the direction of next-day gold price movement. Unlike Naive Bayes, which relies on probabilistic assumptions, LR directly models the decision boundary between classes and serves as a stronger baseline for evaluating linear separability in the transformed feature space. Due to its interpretability and well-established performance in financial classification tasks, LR is used to assess whether the selected features provide sufficient linear discrimination between upward and downward price movements. Hyperparameter tuning is conducted for the Logistic Regression model to evaluate the impact of different regularization strengths, penalty types, solver choices, and class weighting strategies on classification performance. The tuning process explores variations of the regularization parameter 𝐶 , L1 and L2 penalties, multiple optimization solvers, and class weight settings to identify a configuration that provides a balanced trade-off between precision and recall. This analysis enables a systematic assessment of model behavior under different parameter settings and supports the selection of an appropriate Logistic Regression configuration for subsequent evaluation.

TABLE II.

LR HYPERPARAMETER TUNING RESULTS Parameters and Accuracy

No

C

Penal- Solty ver

Class weight

Acc

F1

Mcc

ROC AUC

1

0.001

l1

saga

-

0.583

0.737

0

0.5

2

0.01

l1

saga

-

0.583

0.737

0

0.463

3

0.001

l2

lbfgs

-

0.553

0.683

-0.003 0.471

4

0.01

l2

lbfgs

-

0.525

0.613

0.002 0.477

5

0.1

l1

saga

Balanced

0.489

0.53

-0.024 0.472

6

1

l1

saga

Balanced

0.473

0.501

-0.046 0.484

7

0.1

l2

saga

-

0.529

0.6

0.028 0.484

8

1

l2

saga

Balanced

0.469

0.495

-0.053 0.485

9

10

l2

saga

Balanced

0.471

0.498

-0.049 0.485

10

100

l2

saga

-

0.527

0.596

0.026 0.485

Note: C is the regularization parameter; penalty defines the regularization type (L1 or L2); solver indicates the optimization algorithm; class weight controls class imbalance handling.

The results of the hyperparameter evaluation are summarized in Table II. The Logistic Regression model demonstrates relatively stable performance across different configurations, with noticeable variations influenced by the choice of regularization and solver. The highest F1-score of 0.737 is achieved using 𝐶 = 0.001, L1 regularization, and the saga solver, indicating the most effective balance between precision and recall. Consequently, this configuration is selected as the final Logistic Regression model for comparison with other classifiers. F. Model 3: Support Vector Machine The third model tested is Support Vector Machine (SVM) classifier, which is employed to model short-term gold price direction by constructing an optimal decision boundary between upward and downward price movements. SVM is selected due to its strong capability in handling highdimensional feature spaces and capturing complex relationships that may not be adequately represented by linear classifiers. By leveraging kernel-based transformations, the SVM model enables more flexible decision boundaries, making it suitable for gold price direction prediction based on the engineered features. Hyperparameter tuning is performed for the Support Vector Machine (SVM) model to evaluate the impact of different kernel functions and parameter settings on shortterm gold price direction prediction. Unlike linear classifiers, SVM relies on kernel-based transformations to project input features into higher-dimensional spaces, enabling the model to capture nonlinear relationships between features and price direction. Therefore, several kernel types and corresponding hyperparameters are explored to identify configurations that provide the most discriminative decision boundaries. In this study, multiple kernel functions are examined, including Linear, Radial Basis Function (RBF), Polynomial (PLY), and Sigmoid (SIG) kernels. The linear kernel assumes a linear decision boundary, while the RBF kernel models nonlinear relationships by measuring similarity in feature space. The polynomial kernel captures higher-order feature interactions through adjustable degrees, and the sigmoid kernel approximates neural-network-like activation behavior. Each kernel introduces different levels of model flexibility, which may affect classification performance depending on data characteristics.

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:47:46 UTC from IEEE Xplore. Restrictions apply.

TABLE III.

SVM HYPERPARAMETER TUNING RESULTS Parameters and Accuracy

No

Kernel

C

γ

Deg

c0

Acc

Mcc

ROC AUC

1

Linear

0.1

-

-

-

0.517 0.578 0.0140

0.482

2

Linear

1

-

-

-

0.507 0.562 -0.0003 0.485

3

Linear

100

-

-

-

0.503 0.556 -0.0057 0.486

4

RBF

10

scale

-

-

0.495 0.543 -0.0179 0.482

5

RBF

10

0.01

-

-

0.483 0.524 -0.0355 0.468

6

RBF

1

0. 1

-

-

0.513 0.610 -0.0311 0.489

7

PLY

10

scale

2

1

0.519 0.618 -0.0219 0.479

8

PLY

10

auto

4

0.5 0.479 0.519 -0.0423 0.486

9

PLY

100

auto

2

0.5 0.521 0.621 -0.0198 0.478

10

PLY

100 auto

2

1

0.523 0.622 -0.0147 0.478

11

PLY

100

auto

4

1

0.491 0.536 -0.0233 0.478

12

SIG

1

scale

-

0.5 0.467 0.500 -0.0613 0.462

13

SIG

10

auto

-

1.0 0.481 0.509 -0.0295 0.471

14

SIG

100 scale

-

0.5 0.489 0.511 -0.0092 0.509

F1

Note: C is the regularization parameter; γ (gamma) controls the kernel influence; Deg denotes the polynomial degree; c0 is the independent term in the polynomial kernel.

The hyperparameter tuning results presented in Table III indicate that kernel selection plays a significant role in SVM performance. Among the evaluated configurations, the polynomial kernel achieves the highest F1 score of 0.622 with parameters𝐶 = 100, 𝛾 = 𝑎𝑢𝑡𝑜, degree = 2, and𝐶0 = 1. This suggests that moderate nonlinear feature interactions are effective for modeling gold price direction. In contrast, linear and sigmoid kernels generally exhibit lower classification performance, indicating limited capability in capturing the underlying complexity of the transformed feature space. V. COMPARISON The experimental results of the evaluated machine learning models are presented in Table IV. A comparative analysis is conducted using Naïve Bayes, Logistic Regression, and Support Vector Machine to assess their effectiveness in predicting next-day gold price direction. The reported performance metrics correspond to the best-performing hyperparameter configuration of each model, selected based on the F1-score to ensure a balanced evaluation between upward and downward price movements. As shown in Table IV, Logistic Regression achieves the highest overall performance, with an F1-score of 0.737 and an accuracy of 0.583. This result indicates that the relationship between the engineered features and the target variable can be effectively captured using a linear decision boundary with appropriate regularization. The superior performance of Logistic Regression suggests that the selected feature set provides sufficient discriminatory power without requiring highly complex non-linear modeling. This may also be influenced by the noisy nature of financial time-series data, where simpler models tend to generalize better. The thresholdbased labeling strategy (0.3%) may further affect class distribution and evaluation metrics, while the model coefficients indicate that log_return contributes most to the prediction.

TABLE IV. No

COMPARISON OF MACHINE LEARNING MODELS Performance Metrics Model

Acc

F1

Mcc

ROC AUC

1

Naïve Bayes

0.468

0.495

0.543

-0.017956

2

Logistic Regression

0.583

0.737

0

0.5

3

Support Vector Machine

0.523

0.622 -0.0147

0.478

Note: The reported metrics correspond to the best-performing configuration of each model based on F1-score.

The Support Vector Machine demonstrates competitive performance, obtaining an F1-score of 0.622 and an accuracy of 0.523, which reflects its ability to model non-linear patterns through kernel-based learning. However, the improvement over Logistic Regression remains limited, indicating that additional model complexity yields marginal benefits for this dataset. In contrast, Naïve Bayes records the lowest performance, with an F1-score of 0.495, likely due to its conditional independence assumption, which may not adequately represent inter-feature dependencies in financial time-series data. Overall, the results highlight Logistic Regression as the most reliable and balanced model under the proposed feature engineering framework. VI. CONCLUSION This This study demonstrates that supervised machine learning models can be applied to predict next-day gold price direction using engineered price-based features. By transforming raw price data into log-return, moving average ratio, and volatility features, and applying a threshold-based labeling strategy, the classification task focuses on meaningful price movements while reducing noise. Experimental results show that Logistic Regression achieves the best overall performance, followed by Support Vector Machine, while Naïve Bayes serves as a baseline model with limited effectiveness due to its independence assumptions. This suggests that simpler models such as Logistic Regression may generalize better in this study, while more complex models may suffer from overfitting, indicating that data characteristics strongly influence model performance. Although the predictive performance remains moderate, the results confirm the relevance of the selected features and highlight the potential of machine learning approaches for short-term gold price direction forecasting. • Data Availability Statement The data used in this study are publicly available and can be accessed from the Logam Mulia website at https://www.logammulia.com/id/grafik-harga-emas. This platform provides comprehensive and up-to-date daily gold price. • Credit Authorship Contribution Statement Charles Chrisstianto: Conceptualization, Methodology, Software, Validation, Resources, Data Curation, Writing Original Draft, Visualization. Joel Matthew Setiyanto: Conceptualization, Methodology, Software, Validation, Investigation, Resources, Data Curation, Writing - Original Draft, Visualization. Rizqy Usamah Sjarif: Conceptualization, Methodology, Software, Validation, Writing - Original Draft. Mikail Rifki Ainurrafik: Conceptualization, Methodology, Resources, Writing Original Draft, Visualization. Syarifah Diana Permai: Supervision, Writing – Review and Revision.

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:47:46 UTC from IEEE Xplore. Restrictions apply.

REFERENCES [1]

D. Makala and Z. Li, “Prediction of gold price with ARIMA and SVM,” J. Phys.: Conf. Ser., vol. 1767, pp. 1–8, 2021, doi:10.1088/1742-6596/1767/1/012022. [2] “Forecasting gold price using machine learning methodologies,” Chaos, Solitons & Fractals, vol. 175, 2023. Available: https://www.sciencedirect.com/science/article/abs/pii/S096007792300 9803. [3] H. Yan, “Research on gold price prediction based on LSTM modeling,” Adv. Econ. Manag. Polit. Sci., vol. 94, pp. 202–210, 2024. Available: https://aemps.ewapub.com/article/view/15753. [4] D. R. Puspita Sari et al., “Gold price forecasting using time series modeling on a web platform,” J. Innov. Inf. Technol. Appl., DOI:10.35970/4p33wz16, 2025. Available: https://ejournal.pnc.ac.id/index.php/jinita/article/view/2877. [5] J. Li, “Gold price prediction based on CNN-LSTM,” Education, Science, Technology, Innovation and Life, 2024. Available: https://www.clausiuspress.com/article/12028.html. [6] R. S. Tsay and University of Chicago Graduate School of Business, Analysis of financial time series, Second Edition. John Wiley & Sons, Inc., 2005. [Online]. Available: https://cpb-usw2.wpmucdn.com/blog.nus.edu.sg/dist/0/6796/files/2017/03/analysisof-financial-time-series-copy-2ffgm3v.pdf [7] C.-L. Chang, J. Ilomäki, H. Laurila, and M. McAleer, “Long Run Returns Predictability and Volatility with Moving Averages,” Risks, vol. 6, no. 4, p. 105, Sep. 2018, doi: 10.3390/risks6040105. [8] S. Annas, A. Aswi, M. Abdy, and B. Poerwanto, “Stroke Classification Model using Logistic Regression,” Journal of Physics Conference Series, vol. 2123, no. 1, p. 012016, Nov. 2021, doi: 10.1088/17426596/2123/1/012016. [9] X. Ju, J. Qian, Z. Chen, C. Zhao, and J. Qian, “MULR4FL: Effective fault Localization of Evolution Software based on Multivariate Logistic Regression model,” IEEE Access, vol. 8, pp. 207858–207870, Jan. 2020, doi: 10.1109/access.2020.3037235. [10] I. Ahoudou et al., “Evaluating logistic regression and geographically weighted logistic regression models for predicting orange-fleshed sweet potato adoption intention in Benin,” Scientific Reports, vol. 15, no. 1, p. 8927, Mar. 2025, doi: 10.1038/s41598-025-85173-1. [11] P. M. Mavhemwa, M. Zennaro, P. Nsengiyumva, and F. Nzanywayingoma, “Weighted naïve bayes multi-user classification for adaptive authentication,” Journal of Physics Communications, vol. 8, no. 10, p. 105005, Oct. 2024, doi: 10.1088/2399-6528/ad8a16. [12] W. Wan and W. Li, “A false bank accounts detection method based on naive Bayesian network,” Journal of Physics Conference Series, vol. 1820, no. 1, p. 012094, Mar. 2021, doi: 10.1088/17426596/1820/1/012094. [13] N. Ding, M. Yang, N. Su, S. Qi, and Q. Lu, “Classification of arrester defects based on Naive Bayesian inference,” IOP Conference Series Earth and Environmental Science, vol. 804, no. 4, p. 042006, Jul. 2021, doi: 10.1088/1755-1315/804/4/042006. [14] H. Tan, “Machine Learning algorithm for classification,” Journal of Physics Conference Series, vol. 1994, no. 1, p. 012016, Aug. 2021, doi: 10.1088/1742-6596/1994/1/012016. [15] N. Jiang, “Construction and analysis of vocal music evaluation system based on BP-RBF-SVM integrated neural network,” Journal of Physics Conference Series, vol. 1941, no. 1, p. 012045, Jun. 2021, doi: 10.1088/1742-6596/1941/1/012045. [16] Y. Ye, J. Liu, Y. Hao, and J. Cui, “Evaluating the Geoeffectiveness of Interplanetary Coronal Mass Ejections: Insights from a Support Vector Machine Approach with SHAP Value Analysis,” The Astrophysical Journal, vol. 972, no. 1, p. 52, Aug. 2024, doi: 10.3847/15384357/ad61d7. [17] K. K. Kosasih, W. Astuti, and E. Oey, “License plate recognition system based on principal component analysis and one-against-one multi-class support vector machine,” IOP Conference Series Earth and Environmental Science, vol. 426, no. 1, p. 012038, Feb. 2020, doi: 10.1088/1755-1315/426/1/012038. [18] C. Miller, T. Portlock, D. M. Nyaga, and J. M. O’Sullivan, “A review of model evaluation metrics for machine learning in genetics and genomics,” Frontiers in Bioinformatics, vol. 4, p. 1457619, Sep. 2024, doi: 10.3389/fbinf.2024.1457619. [19] D. Chicco and G. Jurman, “The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification

evaluation,” BMC Genomics, vol. 21, no. 1, p. 6, Jan. 2020, doi: 10.1186/s12864-019-6413-7. [20] D. Chicco and G. Jurman, “The Matthews correlation coefficient (MCC) should replace the ROC AUC as the standard metric for assessing binary classification,” BioData Mining, vol. 16, no. 1, p. 4, Feb. 2023, doi: 10.1186/s13040-023-00322-4. [21] “Gold price chart,” Logammulia. https://www.logammulia.com/id/grafik-harga-emas (accessed Oct. 08, 2025).

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:47:46 UTC from IEEE Xplore. Restrictions apply.
