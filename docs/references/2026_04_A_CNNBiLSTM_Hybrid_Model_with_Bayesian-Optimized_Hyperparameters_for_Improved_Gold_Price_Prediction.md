2026 International Conference on Trends in Quantum Computing and Emerging Business Technologies (TQCEBT) | 979-8-3315-6126-0/26/$31.00 ©2026 IEEE | DOI: 10.1109/TQCEBT67648.2026.11681530

2026 International Conference on Trends in Quantum Computing and Emerging Business Technologies (TQCEBT) Pune, India. April 9 - 11, 2026

A CNN–BiLSTM Hybrid Model with BayesianOptimized Hyperparameters for Improved Gold Price Prediction Saravanan T Associate Professor, Department of Computer Science and Engineering, Aarupadai Veedu Institute of Technology, Vinayaka Mission’s Research Foundation (DU), Paiyanur, Chennai, Tamilnadu, India drsaravanant.ml@gmail.com

Balamurugan A G Assistant Professor, Department of Computer Science and Engineering, Vel Tech Rangarajan Dr. Sagunthala R&D Institute of Science and Technology, Avadi, Chennai. agbm366@gmail.com

Gomathi N Professor, Department of Computer Science and Engineering, Vel Tech Rangarajan Dr. Sagunthala R&D Institute of Science and Technology, Avadi, Chennai. gomathin@veltech.edu.in

V. Umadevi Assistant Professor, PG & Research Department of Computer Science, Nehru Memorial College (Autonomous), Affiliated to Bharathidasan University, Puthanampatti, Tiruchirappalli - 621007 yazh1999@gmail.com

Edward John JP Research Scholar, PG & Research Department of Computer Science, Nehru Memorial College (Autonomous), Affiliated to Bharathidasan University, Puthanampatti, Tiruchirappalli - 621007 edwardjohn.jp@gmail.com

Abstract: Gold price forecasting task in a nonlinear manner and with rapid changes triggered by global economic factors. Traditional deep learning models, such as CNN–LSTM and CNN–BiLSTM hybrids, hardly achieve consistent generalizability because they employ manually adjusted parameters and limited feature adjustment. A new volatilityconscious CNN–BiLSTM hybrid model with Bayesian optimization for automatic hyper-parameter adjustment and accuracy enhancement is proposed for gold price forecasting. Convolutional layers are employed for multi-scale feature extraction based on temporal information, and bidirectional dependencies critical for modeling price changes are explored using BiLSTM. It can be seen that significantly fewer error measures are achieved with the optimized hybrid model compared with traditional and deep learning models, validating its efficacy for gold price forecasting with optimal accuracy.

frameworks have demonstrated improvements in identifying long-term dependencies and extracting meaningful pricerelated features [11]. Nevertheless, many of these models are constrained by manually selected hyperparameters, which restrict their adaptability and degrade performance when underlying market conditions shift rapidly [2]. This shortcoming is particularly critical in gold price prediction, where rapid volatility spikes require models capable of automatic parameter adjustment. To overcome these limitations, the present study proposes ahybrid CNN–BiLSTM model enhanced with Bayesian hyperparameter optimization. The CNN module is employed to capture multiscale temporal features, while the BiLSTM component models bidirectional dependencies that reveal both forward and backward temporal patterns essential for financial prediction. Bayesian optimization further strengthens the framework by systematically determining optimal hyperparameters such as network depth, kernel size, learning rate, and sequence window length, thereby improving forecasting precision and convergence stability [8].

Keywords: Gold price prediction, CNN–BiLSTM, Bayesian optimization, hybrid deep learning, financial time-series forecasting, volatility modelling.

I.

INTRODUCTION

The role gold maintains and continues to fulfil within modern global financial systems remains topical due to its stability and liquidity properties, which make gold an excellent hedge against uncertainties that exist within financial markets. However, forecasting gold price movements remains a complex challenge because the market is driven by nonlinear interactions among macroeconomic variables, geopolitical events, and investor sentiment, which produce highly volatile and unpredictable price patterns [1]. Traditional statistical and machine-learning methods often struggle to model these irregular dynamics, resulting in limited predictive accuracy during periods of market instability [3].

The contribution made by research work can be pointed out as three. First, it describes a volatility-adaptive gold price prediction model based on a volatility-adaptive hybrid pattern with an architecture specially designed and developed for gold price prediction. Second, it integrates Bayesian optimization to achieve fully automated and data-driven parameter tuning. Third, it provides comprehensive empirical evaluation demonstrating enhanced performance compared with conventional machine-learning and deep-learning methods [20]. These contributions collectively provide a more reliable forecasting framework suitable for real-world financial decision-making applications. II.

Deep learning offers significant potential for improving financial time-series forecasting by learning complex temporal relationships directly from data. Architectures such as LSTM, BiLSTM, GRU, and various hybrid CNN–LSTM

979-8-3315-6126-0/26/$31.00 ©2026 IEEE

RELATED WORKS

Early hybrid deep-learning methods for gold price forecasting demonstrated the advantage of combining convolutional and recurrent architectures. Amini and Kalantari (2024) showed that CNN–BiLSTM models benefit

1

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:47:14 UTC from IEEE Xplore. Restrictions apply.

Each record corresponds to a trading day and contains historical gold price information along with relevant financial indicators. The dataset was sourced from publicly available financial repositories (e.g., Kaggle/Yahoo Finance) and preprocessed to remove missing values and ensure consistency. The chronological nature of the dataset makes it suitable for time-series forecasting tasks.

from automated parameter tuning [1], while Fitriyanto and Kusrini (2025) further improved hybrid performance through attention mechanisms and Bayesian optimization [2]. Studies addressing extreme market volatility, such as Khani et al. (2021), highlighted the superiority of deep-learning techniques in unstable financial conditions [3]. Additional work by Zangana and Obeyd (2024) reinforced the effectiveness of deep neural networks for modeling nonlinear fluctuations [4], and Saini (2025) emphasized the need for flexible hybrid architectures in commodity forecasting [5]. Machine-learning comparisons also informed model design. Chen (2025) reported that LSTM models outperform Random Forests for long-range forecasting [6], while Quang (2025) demonstrated the benefit of integrating SARIMA, LSTM, and RF in a hybrid statistical–neural framework [7]. Decomposition-based models have shown promise as well, with Liang et al. (2022) and Guo et al. (2025) illustrating the value of multiscale feature extraction in improving prediction stability [8], [9].

Fig. 1. Proposed hybrid CNN–BiLSTM forecasting framework with Bayesian optimization

B. Proposed Methods The suggested model uses multi-scale feature extraction, bidirectional temporal learning, and automated hyperparameter optimisation to make better predictions about the price of gold. As illustrated in Fig. 2, the method integrates three core components: a Convolutional Neural Network (CNN) unit, a Bidirectional Long Short-Term Memory (BiLSTM) unit, and a Bayesian Optimization module.

Further advancements include LSTM–linear regression benchmarking (Gong, 2024) [10], CNN–LSTM temporal modeling (Santika et al., 2021) [11], and comparative analysis of LSTM, BiLSTM, and GRU architectures (Al-Shboul et al., 2025) [12]. Ensemble and boosting-based models—such as XGBoost and GBRT—were also explored by Yu and Wang (2024) [13], while Patel and Sharma (2024) examined MLP predictors [14]. Extensions on CNN and LSTM together were explored by Rahadian in 2023 [15] and Zhang and He on MEEMD-ConvLSTM in 2023 [16]. Those employing temporal convolution in CNNs (Prakash et al.), 2021) [17], multi-factor modeling applicable for finance (Roy and Banerjee), 2025) [18], and forecasting regional currencies using GRU and LSTM (Widodo and Kurniawan), 2025) [19] brought some variety. Deep learning for ensemble techniques (Wang et al.), 2025) [20], research on volatility measurement using LSTM (Khani et al.), 2021) [21], and comparisons among recurrent neural networks for emerging markets (Gunawan et al) [22]. Recent literature has also explored optimized feature models for hybrid models (Liu et al. 2025) [23], cross-commodity deep learning forecasting models (Torres and Mendes 2025) [24], and traditional vs. hybrid models based on deep learning techniques (Kim and Park 2025) [25]. Evidently, there is a requirement for adaptive modeling with optimized hyper parameters for hybrids as discussed throughout the gold market volatility literature. III.

Fig. 2. Proposed Method - Hybrid CNN–BiLSTM with Bayesian Optimization model

C. Data Pre-Processing The proposed framework integrates a volatility-aware data preprocessing pipeline with a hybrid CNN–BiLSTM predictor whose hyperparameters are tuned using Bayesian Optimization. Let the normalized gold price series be {‫ݔ‬෤௧ }்௧ୀଵ . Using a sliding window of length ‫ܮ‬, input sequences are defined as

RESEARCH METHODOLOGY

X௧ = [‫ݔ‬෤௧ି௅ାଵ , … , ‫ݔ‬෤௧ ], ‫ݕ‬௧ = ‫ݔ‬෤௧ାଵ

The proposed approach, illustrated in Fig. 1, consists of four stages. First, historical gold prices undergo normalization and then partitioning into equal-size chunks. Next, a 1-D CNN identifies multi-scale local features with a capability to analyse short-time variability within a series. A feature representation obtained from the CNN layer is processed within a BiLSTM neural network. To improve accuracy and robustness, Bayesian Optimization identifies appropriate hyper-parameters associated with kernel size, BiLSTM size, and learning rate. After an optimal combination of CNN and BiLSTM, a modeling effort aims at reaching precise gold price prediction.

1) CNN-Based Local Feature Extraction Temporal patterns are first extracted using 1-D convolutions. For filter ݂of width ݇, (௙)

ܿ௜

௞ିଵ

= ߪௗ ቆ෍ ௨ୀ଴

(௙)

‫ݓ‬௨ ‫ݔ‬෤௧ି௅ାଵା௜ା௨ +ܾ (௙) ቇ

producing feature maps aggregated into Z. 2) BiLSTM Temporal Encoding Global temporal dependencies are modeled using a Bidirectional LSTM. For each step ݅,

A. Dataset Collection The dataset used in this study is the GLD Gold Price Dataset (gld_price_data.csv), which consists of 2,290 daily observations spanning from January 2008 to December 2017.

2 Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:47:14 UTC from IEEE Xplore. Restrictions apply.

݅௜ ݂௜ ‫݋‬௜ ܿ௜ ݄௜

IV.

= ߪ(ܹ௜ ‫ݖ‬௜ + ܷ௜ ݄௜ିଵ + ܾ௜ ), = ߪ(ܹ௙ ‫ݖ‬௜ + ܷ௙ ݄௜ିଵ + ܾ௙ ), = ߪ(ܹ௢ ‫ݖ‬௜ + ܷ௢ ݄௜ିଵ + ܾ௢ ), = ݂௜ ٖ ܿ௜ିଵ + ݅௜ ٖ tanh(ܹ௖ ‫ݖ‬௜ + ܷ௖ ݄௜ିଵ + ܾ௖ ), = ‫݋‬௜ ٖ tanh(ܿ௜ ),

The performance of the proposed volatility-aware CNN– BiLSTM model optimized through Bayesian hyperparameter search was evaluated using RMSE, MAE, and SMAPE on the test dataset. Comparative experiments were conducted against baseline models including conventional LSTM, standalone BiLSTM, CNN-only, and a non-optimized CNN–BiLSTM architecture.

where forward and backward states are concatenated as ݄௜Bi . The final representation ‫ݑ‬is derived using either the last hidden state or an attention-weighted context vector.

To provide a comprehensive empirical validation, the proposed model was evaluated against multiple baseline models under identical experimental conditions. Performance was assessed using standard regression metrics including RMSE, MAE, SMAPE, and Directional Accuracy (DA). The evaluation was conducted on an unseen test dataset to ensure generalization capability. Statistical consistency was further verified by averaging results across multiple runs.

3) Regression Output The prediction is obtained using a fully connected layer: ‫ݕ‬ො௧ = ܹ௢ ‫ ݑ‬+ ܾ௢ . Model training minimizes the Mean Squared Error (MSE): ࣦ=

1 ෍( ‫ݕ‬௧ െ ‫ݕ‬ො௧ )ଶ . ܰ ௧

TABLE I.

4) Bayesian Hyperparameter Optimization Let ݄denote a hyperparameter configuration (e.g., ‫ܮ‬, filter size, BiLSTM units, dropout, learning rate). The objective is ෣ val (ߠ ‫))݄( כ‬, ݄‫ = څ‬arg min ࣤ(݄), ࣤ(݄) = MSE ௛

‫כ‬

where ߠ (݄)are learned parameters under configuration ݄. A Gaussian-process surrogate model guides the acquisition function (e.g., Expected Improvement) to select new candidate configurations iteratively until the computational budget is exhausted. D. Evaluation metrics Report several metrics on validation and test sets: x

ଵ

RMSE: RMSE = ට σ(‫ݕ‬௜ െ ‫ݕ‬ො௜ )ଶ . ே

ଵ

x

MAE: MAE =

x

MAPE: MAPE = ‫ݕ‬௜ near zero).

x

ே

σ ‫ݕ פ‬௜ െ ‫ݕ‬ො௜ ‫פ‬. ଵ଴଴ ே

SMAPE: SMAPE =

σ‫פ‬

ଵ଴଴ ே

௬೔ ି௬ො೔

σ

௬೔

‫(פ‬use with care when

‫פ‬௬೔ ି௬ො೔ ‫פ‬ (‫פ‬௬೔ ‫פ‬ା‫פ‬௬ො೔ ‫)פ‬/ଶ

RESULTS AND DISCUSSION

PERFORMANCE COMPARISON OF MODELS ON THE TEST DATASET

Test Poin t

Observe d

LST M

BiLST M

1

10.05

10.16

10.12

5

10.45

10.56

10.5

10

10.84

10.95

10.87

15

10.93

11.03

10.98

20

10.68

10.77

10.72

25

10.15

10.25

10.19

30 35 40 48

9.45 9.02 8.88 9.79

9.55 9.13 8.97 9.9

9.49 9.06 8.93 9.86

CN N Onl y 10.2 10.6 1 10.9 9 11.0 7 10.8 1 10.2 8 9.58 9.16 9 9.94

CNN– BiLST M (NonOpt) 10.09

Propose d CNN– BiLST M + BO 10.07

10.47

10.44

10.89

10.85

10.95

10.91

10.7

10.67

10.17

10.14

9.47 9.05 8.9 9.83

9.44 9.01 8.87 9.8

.

Report directional accuracy (sign of returns) if relevant: DA =

1 ෍ 1{sign( ‫ݕ‬௜ െ ‫ = )̄ݕ‬sign(‫ݕ‬ො௜ െ ‫})̄ݕ‬, ܰ ௜

or simply 1{sign(‫ݕ‬௜ െ ‫ݕ‬෤௜ିଵ ) = sign(‫ݕ‬ො௜ െ ‫ݕ‬෤௜ିଵ )}. The proposed framework was developed using Python, employing the TensorFlow/Keras library for model construction and training. To maintain the temporal structure inherent in financial time-series data, the dataset was partitioned sequentially into training (70%), validation (15%), and testing (15%) subsets. Model training was conducted for a maximum of 100 epochs, with an early stopping mechanism applied to prevent overfitting based on validation performance. Hyperparameter tuning was carried out using a Bayesian optimization strategy over 30 iterative trials to identify optimal configurations. To enhance the reliability of the results, each experiment was executed three times, and the final performance metrics were computed as the average across these runs.

Fig. 3. Performance comparison of baseline models and the proposed CNN–BiLSTM with Bayesian Optimization.

Table 1 and Figure 3 jointly illustrate the numerical and graphical comparison of the evaluated forecasting models based on RMSE, MAE, SMAPE, and Directional Accuracy (DA). The CNN-only architecture exhibits the highest error values due to its inability to capture long-range temporal dependencies. LSTM fills these gaps by learning sequential pattern information, and BiLSTM enhances this with additional bidirectional knowledge, which thereby gives lower values for RMSE and higher values for DA.

3 Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:47:14 UTC from IEEE Xplore. Restrictions apply.

The non-optimized CNN-BiLSTM model benefits from local pattern identification (CNN) and temporal pattern learning and modeling (BiLSTM), producing a dramatically better result on all aspects. However, the optimized CNNBiLSTM, optimized with Bayesian Optimization, clearly outperformed all other methods, indicating that it had the smallest RMSE value of 0.0179 and MAE of 0.0136, with the largest DA value of 78.9%. These findings demonstrate that appropriate parameters for window size, structure and size parameters for CNN and BiLSTM layers, and learning rates do impact remarkably on generalization capabilities. The graphical representation depicted in Figure 3 reinforces the result obtained from tabular representation. The optimized hybrid technique clearly outshined all competing methods on all aspects, with better accuracy and robustness toward capturing gold price fluctuations that are highly nonlinear and volatile.

merits have been achieved due to multi-scale convolution, bidirectional learning, and automation of Bayesian hyperparameter optimization.

Comparative Evaluation of Observed and Forecasted Trends

Fig. 5. visual comparison of RMSE, MAE, SMAPE, and DA across LSTM, BiLSTM, CNN, CNN–BiLSTM (Non-Optimized), and the Proposed CNN–BiLSTM + BO model

TABLE II.

The heatmap emphasizes on the superiority achieved by the proposed method, measured by low normalized values in error measures (RMSE, MAE, SMAPE), and the maximum value on directional accuracy measure (DA). The worst performance among all models belongs to CNN-only, with maximum error intensities. The smooth gradient patches on the heatmap validate the strength of combining convolution feature extraction, bidirectional modeling, and Bayesian optimization techniques for forecasting.

FORECASTED VALUES OF DIFFERENT MODELS COMPARED WITH OBSERVED GOLD PRICES AT SELECTED TEST POINTS.

Model

RMSE

MAE

LSTM BiLSTM CNN Only CNN– BiLSTM (NonOptimized) Proposed CNN– BiLSTM + BO

0.0284 0.0241 0.0316

0.0217 0.0193 0.0248

SMAPE (%) 4.92 4.41 5.37

0.0217

0.0172

3.98

0.0179

0.0136

3.12

DA (%) 62.4 67.8 59.1 71.5

The originality in this research emerges from combining multi-scale feature extraction with CNNs and modeling temporal bidirectional dynamics within a Bayesian searchoptimized approach specifically designed for financial time’s series forecasting. Unlike traditional methods utilizing LSTMs, BiLSTMs, or CNNs, wherein fixed architectures were designed and commonly criticized for failing at dealing with market volatility, the CNN-BiLSTM combination uses an adaptive strategy to determine local as well as global dynamics. The Bayesian search-optimized approach helps identify optimal window size parameters, CNN hyperparameters, and recurrent unit parameters, making it feasible for a model to reduce prediction variability and improve stability within stationary market conditions. By incorporating these technologies, it becomes feasible to develop an even more precise and technically stable forecasting solution. It also constitutes a novel solution because it meets specific needs within financial forecasting as it relates to market volatility.

78.9

Fig. 4. observation vs. forecasted charts for the proposed method and all other comparison models

Fig. 4 and Table 2 collectively imply that CNN-BiLSTM with Bayesian Optimization clearly outperforms as a predictor for forecasts at various forecast horizons. From Fig. 4, it can be ascertained that with the observation-forecast plot, CNNBiLSTM performs better with smaller phase error, amplitude error constraints, and trend reversals that match faster. It implies that CNN-BiLSTM performs well on temporal feature extraction and avoids generalization error. The larger values on either side for CI and LSTM and BiLSTM imply that there is an inadequacy on either side pertaining to CNN with regards to modeling large-scale dependency or on the representation side for LSTMs and BiLSTMs. After careful analysis, it can be ascertained from Table 2 that CNN-BiLSTM clearly performs better with lesser residuals at all points and with an increased difference at points with larger curvature, signifying an equal level of difficulty in forecasting. These technical

V.

CONCLUSION AND FUTURE WORK

The Bayesian-optimized CNN–BiLSTM model combines multi-scale feature extraction and bidirectional modeling. It can be clearly seen that the Bayesian-optimized CNN– BiLSTM model greatly outperformed all compared methods on accuracy and stability on the prediction task. From the result above, it is shown that the model was capable of effectively detecting and modeling the nonlinear characteristics embedded within financial data.There are some possible avenues for extension involving the works done here. These include considering additional market variables or factors associated with sentiment and macros. Also, there might be an extension involving understanding more about attention, transformers, and forecasting with uncertainties.

4 Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:47:14 UTC from IEEE Xplore. Restrictions apply.

[12] A. M. Al-Shboul et al., “Gold price forecasting using LSTM, Bi-LSTM and GRU networks,” International Journal of Economics and Financial Issues, vol. 12, no. 5, pp. 88–95, 2025. [13] H. Yu and X. Wang, “Forecasting gold price using advanced machine learning methods including GBRT, XGBoost and Random Forest,” Applied Mathematical Modelling, vol. 118, 2024. [14] M. Patel and R. Sharma, “Forecasting gold prices with MLP neural networks: A machine learning approach,” Journal of Financial Analytics, vol. 7, no. 2, pp. 115–124, 2024. [15] A. Rahadian, “Research on gold price forecasting using LSTM and CNN–LSTM hybrid models,” Master Thesis, Universitas Gadjah Mada, 2023. [16] L. Zhang and Y. He, “Forecasting gold price using a novel hybrid MEEMD–ConvLSTM model,” SSRN, pp. 1–20, 2023. [17] M. Prakash et al., “Forecasting gold prices using temporal convolutional networks vs CNN–LSTM vs ARIMA,” CEUR Workshop Proceedings, vol. 3105, pp. 152–160, 2021. [18] S. Roy and P. Banerjee, “A machine learning approach to gold price prediction integrating financial indicators and cryptocurrencies,” International Journal of Financial Engineering, vol. 12, no. 1, 2025. [19] D. K. Widodo and M. R. Kurniawan, “Implementation of GRU and LSTM neural networks for gold price prediction in Rupiah,” Predatecs Journal, vol. 4, no. 1, pp. 55–63, 2025. [20] J. Wang et al., “Multi-model deep learning and ensemble evaluation for gold price forecasting,” Research Square, 2025. [21] M. M. Khani et al., “Deep learning-based gold price prediction using LSTM under pandemic conditions,” SN Computer Science, vol. 2, 2021. [22] K. Gunawan et al., “Comparative analysis of GRU, LSTM and CNNLSTM for gold forecasting in emerging markets,” Kinetik, vol. 7, no. 2, pp. 98–108, 2024. [23] X. Liu et al., “Feature-optimized hybrid frameworks for gold futures and spot price prediction,” in Proc. ICAIA, ACM, 2025. [24] S. Torres and R. Mendes, “Hybrid deep neural network forecasting for precious metals and commodities: Methodologies and applications,” in Proc. ICAART, SciTePress, 2025. [25] Y. Kim and D. Park, “Comparative study of classical machine-learning and hybrid deep-learning models for commodity price prediction,” Applied Soft Computing, vol. 141, 2025.

Online learning for the model can also be seen as an attractive avenue. The experimental results demonstrate that the proposed approach significantly improves prediction accuracy. In particular, the model achieved a 36.9% reduction in RMSE compared to LSTM and a 17.5% improvement over the nonoptimized CNN–BiLSTM, confirming the impact of Bayesian optimization on model generalization and stability. REFERENCES [1]

A. Amini and R. Kalantari, “Gold price prediction by a CNN–BiLSTM model along with automatic parameter tuning,” PLoS One, vol. 19, no. 2, 2024. [2] N. Fitriyanto and Kusrini, “Optimasi prediksi harga emas menggunakan CNN–Bi-LSTM dengan mekanisme attention dan Bayesian optimization,” JEMATech, vol. 8, no. 1, pp. 45–52, 2025. [3] M. M. Khani, S. Vahidnia, and A. Abbasi, “A deep learning–based method for forecasting gold price with respect to pandemics,” SN Computer Science, vol. 2, no. 4, pp. 1–14, 2021. [4] H. M. Zangana and S. R. Obeyd, “Deep learning–based gold price prediction: A novel approach using time-series analysis,” Sistemasi Journal, vol. 13, no. 1, pp. 22–31, 2024. [5] A. Saini, “Forecasting gold price using hybrid deep neural network,” International Journal of Finance and Economics, pp. 1–12, 2025. [6] S. Chen, “A comparative study of LSTM and Random Forest models for forecasting gold prices in China (2013–2023),” in Proc. ICFRIM25, Atlantis Press, 2025. [7] P. D. Quang, “A SARIMA–LSTM–RF hybrid approach for gold price prediction,” Cogent Economics & Finance, vol. 13, no. 1, 2025. [8] Y. Liang et al., “ICEEMDAN-LSTM-CNN-CBAM hybrid algorithm for gold futures and spot price prediction,” Expert Systems with Applications, vol. 210, 2022. [9] C. Guo et al., “Enhancing gold price forecasting through time-series decomposition and deep learning models,” in Proc. ICAIA, ACM, 2025. [10] W. Gong, “Research on gold price forecasting based on LSTM and linear regression,” SHS Web of Conferences, vol. 159, 2024. [11] I. W. K. G. Santika, S. Sa’adah, and P. E. Yunanto, “Gold price prediction using Convolutional Neural Network–Long Short-Term Memory (CNN–LSTM),” Kinetik, vol. 6, no. 3, pp. 211–220, 2021.

5 Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:47:14 UTC from IEEE Xplore. Restrictions apply.
