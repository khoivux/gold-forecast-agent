G OLD P RICE P REDICTION U SING L ONG S HORT-T ERM M EMORY AND M ULTI -L AYER P ERCEPTRON WITH G RAY W OLF O PTIMIZER

arXiv:2512.22606v1 [cs.LG] 27 Dec 2025

Hesam Taghipour College of Interdisciplinary Science and Technology University of Tehran Tehran, Iran hesam.taghi.pour@ut.ac.ir

Alireza Rezaee College of Interdisciplinary Science and Technology University of Tehran Tehran, Iran arrezaee@ut.ac.ir

Farshid Hajati School of Science and Technology University of New England Sydney, Australia fhajati@une.edu.au

December 30, 2025

A BSTRACT The global gold market has long attracted financial institutions, banks, governments, funds, and micro-investors. Due to the inherent complexity and interdependence between important economic and political components, accurate forecasting of financial markets remains challenging. Therefore, providing a model that can accurately predict future market behavior is highly valuable. In this paper, we present an artificial intelligence-based algorithm for daily and monthly gold price forecasting. Two long short-term memory (LSTM) networks are responsible for daily and monthly forecasting, and their outputs are integrated into a multilayer perceptron (MLP) network that provides the final forecast of the next day’s prices. The algorithm forecasts the highest, lowest, and closing prices on both daily and monthly time frames. Based on these forecasts, we design a simple trading strategy for live market trading, under which the proposed model achieved a return of approximately 171% in three months. The number of internal neurons in each network is optimized by the Gray Wolf Optimizer (GWO) based on the minimum RMSE. The dataset spans 2010–2021 and includes macroeconomic indicators, energy markets, stock indices, and currency data of developed countries. Our proposed LSTM–MLP model predicts the daily closing price of gold with a mean absolute error (MAE) of $0.21 and the next month’s price with MAE of $22.23.

1

Introduction

Gold has always been traded as a valuable commodity throughout history. With the expansion of banking systems, governments and financial institutions now play an important role in the global gold ounce market. Artificial intelligence algorithms have provided a platform for achieving accurate market predictions to help investors increase profits. Understanding complex relationships among economic variables enables better assessment of price changes, where disturbances in demand and supply cause significant price variations. Kroner et al. proposed a model to predict commodity fluctuations [1]. Hochreiter and Schmidhuber introduced LSTM as a new recurrent neural network architecture that can learn long-term dependencies over more than 1000 discrete-time lags by propagating error through special memory cells [2, 3]. Basheer and Hajmeer reviewed basic issues in the design and computation of artificial neural networks (ANNs) and proposed a generalized methodology for developing ANN-based models [4].

A PREPRINT - D ECEMBER 30, 2025

Sjaastad studied the relationship between exchange rates and gold prices using theoretical and empirical methods, concluding that fluctuations in major exchange rates, especially the US dollar, are a primary source of instability in the world gold market [5]. Shafiee and Topal reviewed the world gold market, investigated the historical trend of gold prices, and compared it with parameters such as oil prices and global inflation, proposing a model to estimate gold prices for the next decade [6]. Schmidhuber provided an overview of deep supervised, unsupervised, and reinforcement learning, as well as evolutionary computation and indirect search methods [7]. Sharma examined the effect of the consumer price index (CPI) from 54 countries on gold prices and found that gold price returns are predictable using CPI [8]. Mo et al. identified strong linkages among the gold market, US dollar, and crude oil market, and studied the effect of the global financial crisis on short-term and long-term memory properties of this volatility [9]. Deng et al. applied deep reinforcement learning to financial signal representation and trading [10]. Fischer and Krauss focused on LSTM applications to financial time series and compared LSTM with random forests and other deep networks within a trading strategy framework [11]. Mirjalili et al. developed the Gray Wolf Optimizer (GWO), a metaheuristic inspired by the hunting mechanism of grey wolves in nature [12]. Sephton and Mann compared long-term fluctuations in gold and crude oil prices via nonlinear attractors [13]. Zakaria et al. used a whale optimization algorithm (WOA) to train an MLP neural network and compared it to PSO–NN, GA–NN, and GWO–NN baselines [14]. More broadly, deep and evolutionary models have been successfully deployed across diverse domains such as face and texture analysis [51, 55, 52, 53, 43, 50, 42, 57, 48], load forecasting [47], medical imaging and disease prediction [49, 54, 58, 56, 72, 59, 60, 61], and control and optimization [66, 62, 63, 67, 68, 69, 70, 76, 75, 64]. In this article, we estimate the global ounce price of gold in both the short and long term. Two LSTM networks are used for daily and monthly forecasting, and one MLP network combines the results from these two networks to produce a final daily forecast. The overall implementation steps are:

1. Design the internal architecture of all networks. The algorithm consists of three main networks, each including three separate subnetworks for the high, low, and closing prices.

2. Use the Gray Wolf Optimizer to determine the number of internal neurons in each layer of each network. The neuron counts for the highest, lowest, and closing prices in all three main networks are optimized separately.

3. Define a simple trading strategy. After the networks make their predictions, the algorithm trades online in the gold market using the forecasted price ranges.

The proposed algorithm therefore consists of nine separate networks, each trained on a different dataset. As a result, the suggested trades have reasonable targets based on these diverse predictions. The data includes daily and monthly gold prices, indicators from other markets, and macroeconomic data from the United States, as illustrated in Figure 1. 2

A PREPRINT - D ECEMBER 30, 2025

Figure 1: Prediction steps of the proposed algorithm: data collection, preprocessing, LSTM-based daily and monthly forecasting, MLP fusion, and trading strategy generation.

2

Related Work

Several studies have addressed gold price prediction using machine learning and metaheuristics. Li used a wavelet neural network (WNN) for gold price forecasting, optimized via an artificial bee colony (ABC) algorithm [15]. Aye et al. developed models based on six significant factors to forecast gold prices [16]. Nassirtoussi et al. focused on intraday fluctuations of currency pairs in the FOREX market using text mining of financial headlines and breaking news [17]. Fan et al. developed an MLP network to predict coal prices with attention to nonlinear behavior and short-term features [18]. Chong et al. predicted stock markets using principal component analysis, autoencoders, and restricted Boltzmann machines, building deep layers from seven feature sets [19]. Kanjilal and Ghosh studied the linkage between gold and crude oil prices using a vector error-correction model with a threshold effect [20]. Liu et al. forecast copper prices using a decision tree model with inputs including crude oil, natural gas, gold, silver, coffee prices, and the Dow Jones index [21]. Hafezi and Akhavan proposed a BAT-optimized ANN model (BNN) for gold price prediction [22]. Akbar et al. performed Bayesian analysis of dynamic linkages among gold price, stock prices, exchange rate, and interest rate [23]. Gheisari et al. leveraged genetic algorithms for job scheduling problems [24], demonstrating the effectiveness of evolutionary approaches in complex optimization. Zhang and Ci introduced a deep belief network (DBN) for gold price volatility forecasting [25]. Ingle and Deshmukh proposed an ensemble deep learning framework (EDLF-DP) that forecasts stock markets using online news data [26]. Jaquart et al. applied machine learning to short-term Bitcoin prediction using sub-hourly technical features [27]. In parallel, sophisticated pattern recognition and forecasting methods have been developed for other domains: offline signature and palmprint verification using geodesic or local-derivative patterns [42, 57], expression- and pose-invariant face recognition [43, 52, 50, 53], short-term load forecasting [47], disease and therapy prediction [49, 54, 72], and COVID-19 diagnosis and software tools [56, 59, 74, 61]. These works demonstrate the robustness of deep and hybrid models in handling noisy, nonlinear, and high-dimensional data. Our work contributes to this literature by: • Combining short-term (daily, technical) and long-term (monthly, macroeconomic) LSTM models with an MLP fusion network to produce next-day forecasts. • Using GWO to optimize network architectures jointly across nine subnetworks (three price components × three main networks). 3

A PREPRINT - D ECEMBER 30, 2025

• Evaluating the model not only via error metrics but also via a concrete trading strategy in a live market environment.

3

Methodology

3.1

Data

In this study, data were collected from 1 January 2010 to the end of September 2021. To facilitate the training process, the data are standardized according to the approach in [28]. Let x denote a raw value; a typical standardization is: x−µ , z= σ where µ and σ are the mean and standard deviation. After standardization, the data are divided into training, validation, and testing sets. Training and validation data are clustered using k-fold cross-validation. Macroeconomic data (GDP, PPI, CPI, inflation, unemployment) are obtained from the US Federal Reserve website. Other data, including gold prices, Dow Jones index, oil prices, and gold trading volume, are collected from https: //finance.yahoo.com. These datasets include the highest, lowest, and closing prices on daily and monthly bases. All steps are implemented in Python using standard data mining libraries. The design—using parallel technical and fundamental datasets—is aligned with multimodal and multi-view integration in other domains, such as combining geometric and texture information for 3D deformable texture and face matching [50, 43, 52] or integrating heterogeneous clinical and imaging biomarkers [49, 72]. 3.2

LSTM Networks

LSTM neural networks belong to the class of recurrent neural networks (RNN), designed to overcome the vanishinggradient problem in standard RNNs [2, 3]. In this study, two independent LSTM networks are designed. The first LSTM network produces daily forecasts of the gold price. Its technical dataset includes daily gold price features (high, low, close), oil price, Dow Jones index, US dollar index, and daily trading volume of gold. These variables directly or indirectly influence gold prices. The second LSTM network forecasts monthly gold prices using a fundamental dataset comprising macroeconomic parameters such as GDP, CPI, PPI, unemployment rate, and inflation rate. In both LSTM networks, a leaky ReLU activation function is used, typically  x, x ≥ 0, f (x) = αx, x < 0, with a small leakage coefficient α (e.g., 0.01). This prevents “dead” neurons by allowing a small gradient when the unit is not active. A dropout layer with dropout rate of 0.01 is used to reduce overfitting. Early stopping is employed with a patience of 5 epochs, restoring the model weights associated with the minimum validation loss. Both LSTM models are compiled using the Adam optimizer, mean squared error (MSE) as the loss function, and mean absolute error (MAE) as an evaluation metric, consistent with prior financial LSTM studies [11]. Similar loss and regularization strategies have been effective in other temporal and spatio-temporal deep models for face and medical data [53, 72]. 3.3

MLP Fusion Network

Multilayer perceptron (MLP) networks consist of input and output layers with one or more hidden layers. With sufficient hidden units, MLPs are universal approximators for continuous functions [29, 30]. In this work, the MLP fusion network combines the outputs of the daily and monthly LSTM models to provide the final next-day prediction. The input to the MLP comprises: • Short-term (daily) forecasts from the first LSTM, • Long-term (monthly) forecasts from the second LSTM. Dropout is set to 0.01, and leaky ReLU is again used as the activation function with a leakage coefficient of 0.01. As with the LSTM models, four folds are used for training and validation, and the test set is held out for final evaluation. The MLP is compiled using Adam, with MSE as the loss and MAE as a metric, and early stopping patience is set to 5. 4

A PREPRINT - D ECEMBER 30, 2025

3.4

Gray Wolf Optimizer

To determine the most appropriate number of neurons in each layer of the networks, we use the Gray Wolf Optimizer (GWO) [12]. Each candidate solution (wolf) encodes the number of neurons in the three layers of a given subnetwork. GWO simulates the hunting behavior of grey wolves, with the best solutions denoted as α, β, and δ wolves guiding the others. All three main networks (two LSTMs and one MLP) have three layers for each of the three price components (high, low, close), leading to nine subnetworks in total. GWO is used to optimize the neuron counts in each layer for each of these nine subnetworks. The fitness function is the RMSE over a validation set; GWO searches for the neuron configuration that minimizes RMSE. The GWO algorithm in this study uses:

• Number of wolves in the herd: 5.

• Number of iterations: 10,

• Maximum neurons per layer: 1024,

• Minimum neurons per layer: 2,

• Number of features per wolf: 3 (one per layer).

Figure 2 shows the overall LSTM–MLP architecture. 5

A PREPRINT - D ECEMBER 30, 2025

Figure 2: Architecture of the proposed LSTM–MLP algorithm. Two LSTM networks handle daily and monthly forecasts, respectively. Their outputs feed into an MLP fusion network that produces final predictions for high, low, and close prices. 3.5

Benchmark Models

We compare the proposed model against several benchmark models commonly used in financial time series forecasting: • Feedforward Neural Network (FNN): A standard multilayer feedforward network used for regression [30]. • Backpropagation Neural Network (BPNN): A classical ANN trained via gradient backpropagation, computing gradients of the loss function and updating weights iteratively [4]. • Radial Basis Function Network (RBF): Networks using radial basis functions (e.g., Gaussian) as activation functions [4]. • General Regression Neural Network (GRNN): A regression model based on kernel estimators that provides smooth interpolation [31]. 6

A PREPRINT - D ECEMBER 30, 2025

• Adaptive Network-Based Fuzzy Inference System (ANFIS): A neuro-fuzzy system that maps inputs to outputs using fuzzy rules and hybrid learning [32]. • Empirical Mode Decomposition (EMD): A decomposition technique using intrinsic mode functions and Hilbert transforms to analyze nonlinear, non-stationary time series [33], used as a preprocessing step for networks such as FNN and ALNN in EMD–FNN–ALNN. • Bat-Inspired Neural Network (BNN): An ANN whose weights are optimized using the BAT algorithm inspired by bat echolocation [34, 22]. • Improved Empirical Mode Decomposition (IEMD) Networks: Enhanced EMD-based architectures, such as IEMD–BPNN–PMR, using intrinsic mode functions combined with BPNN for time series classification and regression [35]. These models provide a comprehensive set of baselines spanning conventional neural, neuro-fuzzy, and metaheuristicoptimized architectures. 3.6

Trading Strategy

The forecasts produced by the algorithm include the daily high, low, and closing prices. These are used to construct candlestick patterns for the next day [36]. Based on these patterns, a simple trading strategy is defined [37]: • The predicted closing price determines the direction (“long” or “short”). • Predicted highs and lows determine suitable entry levels and profit targets. • Orders are placed using pending order types (Buy Stop, Buy Limit, Sell Stop, Sell Limit) in MetaTrader. • The Take-Profit (TP) is set at the predicted target level, and the Stop-Loss (SL) is set to one-third of TP distance to enforce a 3:1 reward-to-risk ratio. • For each trade, 5% of the free margin is risked. With a leverage of 1:100, the lot size is determined by: Lot = f (FreeMargin, Leverage, SL), where the exact function depends on broker specifications. All trades are executed on a demo account with an initial balance of $1,000. The overall trading performance over a three-month period is then measured.

4

Results

4.1

Architecture Optimization

The GWO algorithm is used to determine the optimal number of neurons in each of the three layers for each of the nine subnetworks. Table 1 reports the final neuron configurations, where each entry denotes “layer1–layer2–layer3”. Table 1: Optimal number of neurons in each network (first, second, and third layer). Network Daily LSTM Monthly LSTM Final MLP

High

Close

Low

673–851–810 713–289–533 479–440–393

90–36–69 441–581–671 317–327–362

53–343–97 386–461–381 105–275–319

Figures 3, 4, and 5 illustrate the optimization process for the first, second, and third networks, respectively, showing RMSE versus iteration for high, close, and low subnetworks. 7

A PREPRINT - D ECEMBER 30, 2025

Figure 3: Optimization of neuron counts for the daily LSTM subnetworks: High (left), Close (middle), Low (right).

Figure 4: Optimization of neuron counts for the monthly LSTM subnetworks: High (left), Close (middle), Low (right).

Figure 5: Optimization of neuron counts for the MLP fusion subnetworks: High (left), Close (middle), Low (right). 4.2

Prediction Accuracy

After fixing the architectures, the networks are trained and evaluated on the test set (approximately 10% of the total data). Prediction errors are reported using RMSE and MAE. Table 2 summarizes the results for daily and monthly forecasts, with units in US dollars. Table 2: Prediction errors for Low, Close, and High prices on daily and monthly time frames. Daily

Monthly

Metric

Low

Close

High

Low

Close

High

RMSE MAE

0.24 0.19

0.28 0.21

0.23 0.15

25.65 21.74

26.07 22.23

29.31 22.98

These results indicate that the proposed LSTM–MLP model achieves high accuracy in predicting the daily and monthly gold prices, with particularly low errors for the daily close and monthly close series. As argued by Willmott and Matsuura [38], MAE is often a more interpretable and robust measure than RMSE for average model performance. Similar error scales and improvements over baselines have been reported in other forecasting applications, including load forecasting and disease prediction [47, 54, 49]. 8

A PREPRINT - D ECEMBER 30, 2025

4.3

Trading Performance

Figure 6 shows the equity curve for algorithmic trading based on the model’s signals using the simple daily strategy described earlier, over a three-month period on a demo account starting from $1,000.

Figure 6: Result of trading using the model’s daily signals over three months. The strategy achieved an approximate return of 172–173%. The strategy produced a return of approximately 172–173% over three months, demonstrating that the model’s forecasts, when embedded in a consistent trading framework, can lead to profitable decisions. This stands in contrast to much of the prior literature, which reports only prediction errors without assessing live trading performance [15, 16, 22, 25]. The focus on end-to-end pipelines—from prediction to action—parallels recent work in medical decision support and resource allocation [49, 60, 56, ?]. 4.4

Comparison with Benchmark Models

Tables 3 and 4 compare our daily and monthly forecasts with several benchmark models. Table 3: Comparison of daily forecasts (MAE) with benchmark models. Model

MAE (Daily)

Reference

9.82 8.97 3.35 2.17 0.21

[4] [30] [33, 35] [35] This work

BPNN FNN EMD–FNN–ALNN IEMD–BPNN–PMR Proposed LSTM–MLP

Table 4: Comparison of monthly forecasts (RMSE) with benchmark models. Model

RMSE (Monthly)

Reference

124.36 74.19 29.48 21.26 26.07

[4] [30] [32] [22, 34] This work

RBF MLP ANFIS BNN Proposed LSTM–MLP

The proposed model significantly outperforms classical neural and EMD-based models in daily forecasting and achieves competitive performance for monthly forecasts relative to advanced metaheuristic-optimized networks.

5

Discussion

We proposed a technique that combines LSTM and MLP neural networks, together with GWO-based architecture optimization, to predict the global ounce price of gold on daily and monthly time frames. The algorithm integrates macroeconomic data and information from related markets, providing a richer feature space than many previous studies [6, 8, 9, 13, 14, 25]. 9

A PREPRINT - D ECEMBER 30, 2025

Our experimental results show that: • The daily forecast achieves MAE and RMSE of approximately $0.21 and $0.28 for the closing price, and as low as $0.15 and $0.23 for the low price. • Monthly forecasts achieve MAE and RMSE of approximately $22.23 and $26.07 for the closing price. • In live demo trading, a simple strategy using the model’s forecasts achieved a return of about 173% over three months. Notably, many earlier works evaluated their models only via error metrics, without reporting performance in a trading setting. Our analysis bridges this gap by showing that the forecasts can translate into profitable algorithmic trading, building on broader insights from algorithmic trading research [41, 40] and high-performance implementations in other domains [76, 75, 44, 45, 46]. Economic cycles and regime shifts are important topics that could further enhance this study. Grinin et al. discussed how economic cycles and crises can emerge from random discrete events [39], which suggests that incorporating regime-switching or cycle-aware components into the model might improve robustness. Moreover, news and socialmedia signals have been shown to influence market fluctuations [40, 17, 26], and could be integrated as additional input streams in future versions of the model. In addition, methodological ideas from other successful applications—such as derivative-based dynamic texture descriptors [53], geodesic-based representations [50, 42], and attention-based clinical models [49, 54, 72]—could inspire more interpretable or robust architectures for financial forecasting.

6

Conclusion

In this paper, we predicted the global gold ounce price using LSTM and MLP neural networks, with the Gray Wolf Optimizer used to enhance model performance by optimizing neuron counts. Forecasts were performed on daily and monthly time frames and included high, low, and closing prices. The model leveraged macroeconomic indicators, energy prices, stock indices, and other market variables. Gray wolves optimized the internal architectures of nine subnetworks, which were then trained to predict gold prices. The algorithm achieved MAE and RMSE of approximately $0.15 and $0.23 (daily low) and $22.98 and $29.31 (monthly high). These errors are favorable compared with benchmark models, and the trading performance was strong, with an approximate 173% return over three months on a demo account. For future work, additional data sources such as sentiment indices, microblog data, and web search trends [40, 27] could be incorporated. Furthermore, extending the model to other precious metals or commodities and integrating more sophisticated risk-management and portfolio-allocation strategies would be natural next steps. Given the success of related AI frameworks in other domains—from smart grids and control [47, 69, 70, 66, 62, 63, 73] to medical imaging and decision support [49, 56, 72, 58, 59, 60, 78, 79], we anticipate that similar hybrid and interpretable designs will further advance financial time-series forecasting.

References [1] K. F. Kroner, K. P. Kneafsey, and S. Claessens. Forecasting volatility in commodity markets. Journal of Forecasting, 14(2):77–95, 1995. [2] S. Hochreiter and J. Schmidhuber. Long short-term memory. Neural Computation, 9(8):1735–1780, 1997 [3] F. A. Gers, J. Schmidhuber, and F. Cummins. Learning to forget: Continual prediction with LSTM. Neural Computation, 12(10):2451–2471, 2000. [4] I. A. Basheer and M. Hajmeer. Artificial neural networks: Fundamentals, computing, design, and application. Journal of Microbiological Methods, 43(1):3–31, 2000. [5] L. A. Sjaastad. The price of gold and the exchange rates: Once again. Resources Policy, 33(2):118–124, 2008. [6] S. Shafiee and E. Topal. An overview of global gold market and gold price forecasting. Resources Policy, 35(3):178–189, 2010. [7] J. Schmidhuber. Deep learning in neural networks: An overview. Neural Networks, 61:85–117, 2015. [8] S. S. Sharma. Can consumer price index predict gold price returns? Economic Modelling, 55:269–278, 2016. [9] B. Mo, H. Nie, and Y. Jiang. Dynamic linkages among the gold market, US dollar and crude oil market. Physica A: Statistical Mechanics and its Applications, 491:984–994, 2018. 10

A PREPRINT - D ECEMBER 30, 2025

[10] Y. Deng, F. Bao, Y. Kong, Z. Ren, and Q. Dai. Deep direct reinforcement learning for financial signal representation and trading. IEEE Transactions on Neural Networks and Learning Systems, 28(3):653–665, 2016. [11] T. Fischer and C. Krauss. Deep learning with long short-term memory networks for financial market predictions. European Journal of Operational Research, 270(2):654–669, 2018. [12] S. Mirjalili, S. M. Mirjalili, and A. Lewis. Grey wolf optimizer. Advances in Engineering Software, 69:46–61, 2014. [13] P. Sephton and J. Mann. Gold and crude oil prices after the great moderation. Energy Economics, 71:273–281, 2018. [14] Z. Alameer, M. Abd Elaziz, A. A. Ewees, H. Ye, and Z. Jianhua. Forecasting gold price fluctuations using improved multilayer perceptron neural network and whale optimization algorithm. Resources Policy, 61:250–260, 2019. [15] B. Li. Research on WNN modeling for gold price forecasting based on improved artificial bee colony algorithm. Computational Intelligence and Neuroscience, 2014:1–10, 2014. [16] G. C. Aye, R. Gupta, S. Hammoudeh, and W. J. Kim. Forecasting the price of gold using dynamic model averaging. International Review of Financial Analysis, 41:257–266, 2015. [17] A. K. Nassirtoussi, S. Aghabozorgi, T. Y. Wah, and D. C. L. Ngo. Text mining of news-headlines for FOREX market prediction: A multi-layer dimension reduction algorithm with semantics and sentiment. Expert Systems with Applications, 42(1):306–324, 2015. [18] X. Fan, L. Wang, and S. Li. Predicting chaotic coal prices using a multi-layer perceptron network model. Resources Policy, 50:86–92, 2016. [19] E. Chong, C. Han, and F. C. Park. Deep learning networks for stock market analysis and prediction: Methodology, data representations, and case studies. Expert Systems with Applications, 83:187–205, 2017. [20] K. Kanjilal and S. Ghosh. Dynamics of crude oil and gold price post 2008 global financial crisis–new evidence from threshold vector error-correction model. Resources Policy, 52:358–365, 2017. [21] C. Liu, Z. Hu, Y. Li, and S. Liu. Forecasting copper prices by decision tree learning. Resources Policy, 52:427–434, 2017. [22] R. Hafezi and A. Akhavan. Forecasting gold price changes: Application of an equipped artificial neural network. AUT Journal of Modeling and Simulation, 50(1):71–82, 2018. [23] M. Akbar, F. Iqbal, and F. Noor. Bayesian analysis of dynamic linkages among gold price, stock prices, exchange rate and interest rate in Pakistan. Resources Policy, 62:154–164, 2019. [24] S. Gheisari, A. Rezaee, and F. Hajati. Solving job scheduling problem using genetic algorithm. In International Conference on Advanced Information Networking and Applications, pages 533–540. Springer, 2021. [25] P. Zhang and B. Ci. Deep belief network for gold price forecasting. Resources Policy, 69:101806, 2020. [26] V. Ingle and S. Deshmukh. Ensemble deep learning framework for stock market data prediction (EDLF-DP). Global Transitions Proceedings, 2(1):47–66, 2021. [27] P. Jaquart, D. Dann, and C. Weinhardt. Short-term bitcoin market prediction via machine learning. The Journal of Finance and Data Science, 7:45–66, 2021. [28] M. Shanker, M. Y. Hu, and M. S. Hung. Effect of data standardization on neural network training. Omega, 24(4):385–397, 1996. [29] R. Hecht-Nielsen. On the algebraic structure of feedforward network weight spaces. In Advanced Neural Computers, pages 129–135. Elsevier, 1990. [30] K. Hornik, M. Stinchcombe, and H. White. Multilayer feedforward networks are universal approximators. Neural Networks, 2(5):359–366, 1989. [31] D. F. Specht. A general regression neural network. IEEE Transactions on Neural Networks, 2(6):568–576, 1991. [32] J.-S. Jang. ANFIS: adaptive-network-based fuzzy inference system. IEEE Transactions on Systems, Man, and Cybernetics, 23(3):665–685, 1993. [33] N. E. Huang et al. The empirical mode decomposition and the Hilbert spectrum for nonlinear and non-stationary time series analysis. Proceedings of the Royal Society of London. Series A: Mathematical, Physical and Engineering Sciences, 454(1971):903–995, 1998. [34] X.-S. Yang. A new metaheuristic bat-inspired algorithm. In Nature Inspired Cooperative Strategies for Optimization (NICSO 2010), pages 65–74. Springer, 2010. 11

A PREPRINT - D ECEMBER 30, 2025

[35] S. Zhou, K. K. Lai, and J. Yen. A dynamic meta-learning rate-based model for gold market forecasting. Expert Systems with Applications, 39(6):6168–6173, 2012. [36] B. R. Marshall, M. R. Young, and L. C. Rose. Candlestick technical trading strategies: Can they create value for investors? Journal of Banking & Finance, 30(8):2303–2323, 2006. [37] J. Conrad and G. Kaul. An anatomy of trading strategies. The Review of Financial Studies, 11(3):489–519, 1998. [38] C. J. Willmott and K. Matsuura. Advantages of the mean absolute error (MAE) over the root mean square error (RMSE) in assessing average model performance. Climate Research, 30(1):79–82, 2005. [39] L. Grinin, A. Tausch, and A. Korotayev. Economic Cycles, Crises, and the Global Periphery. Springer, 2016. [40] N. Oliveira, P. Cortez, and N. Areal. The impact of microblogging data for stock market prediction: Using Twitter to predict returns, volatility, trading volume and survey sentiment indices. Expert Systems with Applications, 73:125–144, 2017. [41] G. Nuti, M. Mirghaemi, P. Treleaven, and C. Yingsaeree. Algorithmic trading. Computer, 44(11):61–69, 2011. [42] S. Abdoli and F. Hajati. Offline signature verification using geodesic derivative pattern. In 2014 22nd Iranian Conference on Electrical Engineering (ICEE), pages 1018–1023. IEEE, 2014. [43] F. Ayatollahi, A. A. Raie, and F. Hajati. Expression-invariant face recognition using depth and intensity dual-tree complex wavelet transform features. Journal of Electronic Imaging, 24(2):023031, 2015. [44] L. Barolli. Advanced Information Networking and Applications: Proceedings of the 38th International Conference on Advanced Information Networking and Applications (AINA-2024), Volume 2. Springer Nature, 2024. [45] L. Barolli, P. Hellinckx, and T. Enokido. Advances on Broad-Band Wireless Computing, Communication and Applications: Proceedings of the 14th International Conference on Broad-Band Wireless Computing, Communication and Applications (BWCCA-2019). Springer Nature, 2019. [46] L. Barolli, M. Takizawa, F. Xhafa, and T. Enokido. Web, Artificial Intelligence and Network Applications: Proceedings of the Workshops of the 33rd International Conference on Advanced Information Networking and Applications (WAINA-2019). Springer, 2019. [47] R. Barzamini, F. Hajati, S. Gheisari, and M. Motamadinejad. Short term load forecasting using multi-layer perception and fuzzy inference systems. Journal of Applied Sciences, 12(1):40–47, 2012. [48] D. Cremers, I. Reid, H. Saito, and M.-H. Yang. Computer Vision–ACCV 2014: 12th Asian Conference on Computer Vision, Singapore, Singapore, November 1-5, 2014, Revised Selected Papers, Part V. Springer, 2015. [49] S. Fiorini, F. Hajati, A. Barla, and F. Girosi. Predicting diabetes second-line therapy initiation in the Australian population via timespan-guided neural attention network. PLOS ONE, 10(14):e0211844, 2019. [50] F. Hajati, A. Cheraghian, S. Gheisari, Y. Gao, and A. S. Mian. Surface geodesic pattern for 3D deformable texture matching. Pattern Recognition, 62:21–32, 2017. [51] F. Hajati, K. Faez, and S. K. Pakazad. An efficient method for face localization and recognition in color images. In Systems, Man and Cybernetics, 2006. SMC’06. IEEE International Conference on, volume 5, pages 4214–4219. IEEE, 2006. [52] F. Hajati, A. A. Raie, and Y. Gao. Pose-invariant 2.5D face recognition using geodesic texture warping. In 2010 11th International Conference on Control Automation Robotics & Vision, pages 1837–1841. IEEE, 2010. [53] F. Hajati, M. Tavakolian, S. Gheisari, Y. Gao, and A. S. Mian. Dynamic texture comparison using derivative sparse representation: Application to video-based face recognition. IEEE Transactions on Human-Machine Systems, 47(6):970–982, 2017. [54] P. Mahajan, S. Uddin, F. Hajati, M. A. Moni, and E. Gide. A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets. Health and Technology, 14(3):597–613, 2024. [55] S. K. Pakazad, K. Faez, and F. Hajati. Face detection based on central geometrical moments of face components. In Systems, Man and Cybernetics, 2006. SMC’06. IEEE International Conference on, pages 4225–4230. IEEE, 2006. [56] A. Sadeghi, M. Sadeghi, A. Sharifpour, M. Fakhar, Z. Zakariaei, and F. Hajati. Potential diagnostic application of a novel deep learning-based approach for COVID-19. Scientific Reports, 14(1):280, 2024. [57] F. Shojaiee and F. Hajati. Local composition derivative pattern for palmprint recognition. In 2014 22nd Iranian Conference on Electrical Engineering (ICEE), pages 965–970. IEEE, 2014. [58] C. J. P. Sopo, F. Hajati, and S. Gheisari. DeFungi: Direct mycological examination of microscopic fungi images. arXiv preprint arXiv:2109.07322, 2021. 12

A PREPRINT - D ECEMBER 30, 2025

[59] A. Tavakolian, F. Hajati, A. Rezaee, A. O. Fasakhodi, and S. Uddin. Fast COVID-19 versus H1N1 screening using optimized parallel inception. Expert Systems with Applications, 204:117551, 2022. [60] A. Tavakolian, A. Rezaee, F. Hajati, and S. Uddin. Hospital readmission and length-of-stay prediction using an optimized hybrid deep model. Future Internet, 15(9):304, 2023. [61] S. Wang, H. Lu, A. Khan, F. Hajati, M. Khushi, and S. Uddin. A machine learning software tool for multiclass classification. Software Impacts, 13:100383, 2022. [62] M. Karimi and A. Rezaee. Regularization of the Cauchy problem for the Helmholtz equation by using Meyer wavelet. Journal of Computational and Applied Mathematics, 320:76–95, 2017. [63] B. Mohamadzade and A. Rezaee. Compact and broadband dual sleeve monopole antenna for GSM, WiMAX and WLAN application. Microwave and Optical Technology Letters, 59(6):1271–1277, 2017. [64] M. Ramezani, M. Amiri Atashgah, and A. Rezaee. A fault-tolerant multi-agent reinforcement learning framework for unmanned aerial vehicles–unmanned ground vehicle coverage path planning. Drones, 8(10):537, 2024. [65] A. Rezaee. Genetic symbiosis algorithm generating test data for constraint automata. Applied and Computational Mathematics, 6(1):126–137, 2008. [66] A. Rezaee. Using genetic algorithms for designing of FIR digital filters. ICTACT Journal on Soft Computing, 1(1):18–22, 2010. [67] A. Rezaee. Determining PID controller coefficients for the moving motor of a welder robot using fuzzy logic. Automatic Control and Computer Sciences, 51(2):124–132, 2017. [68] A. Rezaee. Design, construction and evaluation of a digital hand-pushed penetrometer. International Journal of Advanced Smart Sensor Network Systems, 7(1):1–10, 2017. [69] A. Rezaee. Model predictive for mobile robot control. Transactions on Environment and Electrical Engineering, 2(2):17–22, 2017. [70] A. Rezaee and M. K. Golpayegani. Intelligent control of cooling-heating systems by using emotional learning. Electronics and Electrical Engineering, 18(4):26–30, 2012. [71] A. Rezaee and M. Pajohesh. Suspension system control with fuzzy logic. Journal of Communications Technology, Electronics and Computer Science, 6:1–5, 2016. [72] A. Sadeghi, F. Hajati, A. Rezaee, M. Sadeghi, A. Argha, and H. Alinejad-Rokny. 3DECG-Net: ECG fusion network for multi-label cardiac arrhythmia detection. Computers in Biology and Medicine, 182:109126, 2024. [73] H. Taghvaee, S. M. Seyyedi, and A. Rezaee. Design of Metamaterial Dual Band Absorber. In The Third Iranian Conference on Engineering Electromagnetic, 2014. [74] A. Tavakolian, F. Hajati, A. Rezaee, A. O. Fasakhodi, and S. Uddin. Source code for optimized parallel inception: A fast COVID-19 screening software. Software Impacts, 13:100337, 2022. [75] E. Gavagsaz, A. Rezaee, and H. Haj Seyyed Javadi. Load balancing in reducers for skewed data in MapReduce systems by using scalable simple random sampling. The Journal of Supercomputing, 74(7):3415–3440, 2018. [76] A. Rezaee, A. M. Rahmani, A. Movaghar, and M. Teshnehlab. Formal process algebraic modeling, verification, and analysis of an abstract fuzzy inference cloud service. The Journal of Supercomputing, 67(2):345–383, 2014. [77] S. Sarvghad, A. Rezaee, and F. Masomi. On the relationship between thinking styles and self-efficacy of pre-university students in Shiraz. 2011. [78] I. Shahramian, E. Akhlaghi, A. Ramezani, A. Rezaee, N. Noori, and E. Sharafi. A study of leptin serum concentrations in patients with major beta-thalassemia. Iranian Journal of Pediatric Hematology and Oncology, 3(2):59, 2013. [79] I. Shahramian, M. Razzaghian, A. A. Ramazani, G. A. Ahmadi, N. M. Noori, and A. R. Rezaee. The correlation between troponin and ferritin serum levels in the patients with major beta-thalassemia. International Cardiovascular Research Journal, 7(2):51, 2013.

13
