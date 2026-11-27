2026 International Conference on Digital Transformation, Innovation & Sustainable Development (DTISD) | 979-8-3195-1816-3/26/$31.00 ©2026 IEEE | DOI: 10.1109/DTISD69661.2026.11668201

Deep Learning Framework for Gold Price Forecasting Integrating Market Sentiment Mutaz Abdel Wahed Department of Networks and cybersecurity Jadara University Irbid, Jordan mutaz@jadara.edu.jo

Murad Bashabsheh Deptment of Robotics and Artificial Intelligence Jadara University Irbid, Jordan m.bashabsheh@jadara.edu.jo

Abstract—Forecasting gold prices is a challenging task due to nonlinear market dynamics, macroeconomic uncertainty, and rapidly changing investor sentiment. This paper proposes TFANet, a Temporal-Fusion Attention Network that integrates Long Short-Term Memory (LSTM), Random Forest, and an adaptive attention mechanism for gold price forecasting. The framework combines historical gold prices, macroeconomic indicators, and sentiment scores extracted from financial tweets using FinBERT. The LSTM component captures temporal dependencies in sequential market data, while the Random Forest component models nonlinear feature interactions. An attention-based fusion layer dynamically weights the contribution of each information stream according to market conditions. Experiments were conducted using daily gold market data from January 2024 to October 2025 with a next-day forecasting horizon. Results demonstrate that TFA-Net outperforms standalone LSTM and Random Forest models, achieving the lowest forecasting error with a MAPE of 1.2%. The findings confirm that hybrid architecture combined with sentiment-aware modeling significantly improve forecasting performance and robustness in volatile financial environments. Keywords—Gold Price Prediction, Deep Learning, Attention Mechanism, Sentiment Analysis, Hybrid Models, Market modeling.

I.

INTRODUCTION

Gold remains one of the most important safe-haven financial assets used for hedging, portfolio diversification, and preserving value during periods of macroeconomic uncertainty and geopolitical instability [1]. This two-sidedness of gold as a commodity and a money asset puts it at the heart of financial stability worldwide, especially in times of crisis, such as armed conflict, imposing sanctions, and some cases of currency devaluation [2]. In the past, investors would flock more into gold when the traditional equity markets were performing poor or the geopolitical stressors were on the rise and this contributes to the exposure of gold as a safe-haven tool [3]. Properly predicting the price of gold is not only a speculative exercise but a strategic matter to the central banks, sovereign wealth funds, portfolio managers, algorithmic traders, and policymakers who rely on forward-looking risk indicators when making decisions relating to the use of reserves or to stabilization policies [4]. The dislocation of the market is fast and harsh, posing a serious problem to traditional financial analytics. In particular, the more or less twofold increase in the price growth of the asset, namely, at an approximate +92.90 percent jump off the bottom of 1,987.20 during the 22-month period of January 2024 to October

Maen Alzubi Department of Software Engineering Jadara University Irbid, Jordan m.alzubi@jadara.edu.jo

2025 was admittedly triggered by a series of intensifying international geopolitical events and the consequent changes in the international trade and currency policy. This renders the period an ideal case of external shock leading internal financial performance [5]. Figure 1 shows the price movement in 485 trading days, which depicts the amazing total increment of +92.90% between the lowest price, which is recorded as 1,987.20, and the highest price of 3,933.31 (due to changes in geopolitics and policies.

Fig. 1. Time Series Visualization of Gold Price Performance (January 2024 – October 2025)

The price of gold is not often linear and stable, and reacts dynamically to a complex of macroeconomic fundamentals, world market volatility and geopolitical shocks. Although conventional statistical forecasting models such as ARIMA or GARCH might be helpful in understanding stationary environments, they have poor performance in predicting nonlinear regime shifts or spikes in uncertainty [6]. Second, financial news and social media contain important information spillovers absent in the historical pricing databased models, which can be viewed as early warning of price shocks [7]. Therefore, to achieve the desired level of highprecision prediction what is actually required is a model that is capable of consuming varying information streams and adjusting itself to changing conditions [8]. In this paper, the authors discuss these issues by suggesting TFA-Net, a hybrid deep learning model capable of taking advantage of multimodal inputs in order to find both temporal market patterns and intricate fundamental relationships. In addition to the traditional time-series forecasting, the present paper incorporates the historical price data, macroeconomic indicators and news-driven sentiment into a single architecture. The architecture has parallel streams of data,

979-8-3195-1816-3/26/$31.00 ©2026 IEEE Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:47:31 UTC from IEEE Xplore. Restrictions apply.

with sequential dependencies being represented by LSTM network and arbitrary non-linear interactions between features being represented by a Random Forest. The attention mechanisms used to combine these streams dynamically consider that in various market regimes, increased weights can be flexibly determined to the most salient streams (technical, fundamental, and even sentiment driven) of the signals. Such a framework is important in the turbulent economic conditions where geopolitical events and fluctuating sentiment may trigger a safe-haven rush into gold in real-time. The multimodal and robust method of forecasting is not only a scientific, but also a financial risk management challenge, which provides superior information in the decision-making of both investment and policy. Unlike existing hybrid forecasting approaches that mainly focus on either sequential modeling or feature-based learning, the proposed TFA-Net framework integrates temporal learning, nonlinear feature interaction modeling, and adaptive attention-based fusion within a unified architecture. In addition, the framework incorporates market sentiment extracted from financial tweets using FinBERT to improve forecasting robustness under volatile market conditions. The purpose of this research is to: 1. Design a new data-based forecasting framework, that is, TFA-Net, that incorporates historical market data, macroeconomic fundamentals, and market sentiment into an integrated hybrid architecture including LSTM networks, Random Forest, and the Attention mechanism. 2. Evaluate the performance of proposed TFA-Net model against known benchmark models to identify predictive accuracy of the gold price forecast. 3. Determine whether the incorporation of market sentiment data and hybrid modelling strategy brought about any significant improvement in the accuracy and strength of the forecasts relative to models that were built on either pure technical data or fundamental data. II. LITERATURE REVIEW The studies of gold price prediction have been advancing through decades, starting with a simple regression model up to advanced machine learning and deep learning architecture [9][10]. The initial types of econometric models, e.g. ARIMA, VAR and GARCH, capture volatility clustering and mean reversion but are highly reliant on stationarity assumptions [11]. Although they come in handy when markets are stable, the models fail miserably during the geopolitical upheavals and price dynamics are highly dissimilar to previous trends in such periods. Put differently, time and time again, geopolitical crises cause price surges, which are barely predictable using linear models. Such drawbacks have led to the emergence of machine learning models including Support Vector Machines, Random Forests, and Gradient Boosting systems that are more effective than their classical counterparts in that they are able to capture nonlinear effects. Among them, Random Forest has turned out to be highly effective in practice because of its strength in mixed data types and its capability to capture complex interaction of features without some strong assumptions about underlying distributions [12].

Deep learning was a paradigm shift because it allowed neural networks to directly learn temporal dependencies based on raw data. The LSTM networks emerged as a powerful tool due to gated memory cells that retain long term patterns over time sequences. Different researchers have shown that LSTMs have been able to predict commodities better than the conventional benchmarks during turbulent times. Nevertheless, the pure LSTMs still fail to capture the complex and nonlinear relations within their fixed set of features [13]. This has triggered a growing interest in the hybrid models, which bring together the strength of different algorithms. Even though a few publications have used CNNs with LSTMs to capture both local trends in the short term and long-term dependencies, an alternative force is the merging of recurrent networks with ensemble models. Recent research trends have also widened from pure quantitative time-series data to include qualitative indicators: NLP based text mining is used to extract sentiment cues in financial news and social media. The GPR Index is a structured feature that is increasingly utilized. It also considers the fact that gold markets are subject to a plethora of factors: economic indicators, political instability as perceived, and investor sentiment among others. Nevertheless, the main weakness of most of these existing models is that most of them do not dynamically adapt the most salient signals of different origin, whether they are temporal, fundamental, or sentiment-based at the time of market shocks. Such a gap drives the incorporation of Attention mechanisms that are able to capture dynamically important weights across features and time steps. Attention enhances interpretability and predictive accuracy by enhancing the most salient signals [14]. Therefore, this current study proposes the contribution of the TFA-Net architecture, which is a hybrid model that combines LSTM, Random Forest, and an Attention mechanism. It is on the border of time-series analysis, ensemble learning, and interpretable AI with a specific design to combine temporal, fundamental, and sentiment data to achieve strong gold price forecasting. Recent hybrid forecasting studies have attempted to improve gold price prediction by combining deep learning and ensemble learning approaches. LSTM-based architecture has demonstrated strong capability in capturing temporal dependencies and forecasting financial market movements [15]. In parallel, attention mechanisms have significantly enhanced feature fusion and adaptive weighting in modern deep learning systems [16]. In [9] proposed an LSTM-autoencoder framework for capturing latent temporal representations in gold price movements, while [13] introduced a hybrid LSTM–Transformer architecture with multi-scale feature fusion to improve forecasting accuracy. Although these approaches demonstrated improved predictive capability compared with traditional models, most existing studies primarily focus on sequential learning and do not fully integrate adaptive fusion between temporal, nonlinear, and sentiment-driven information streams. In addition, the incorporation of market sentiment remains limited in many hybrid forecasting frameworks. Motivated by these limitations, the proposed TFA-Net framework combines LSTM, Random Forest, and attention-based adaptive fusion

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:47:31 UTC from IEEE Xplore. Restrictions apply.

with sentiment-aware modeling to provide a comprehensive and robust forecasting architecture. III.

more

METHODOLOGY

The methodological framework of this research offers a systematic examination of the effect of market sentiment in the prediction of the dynamics of gold prices by suggesting a new hybrid machine learning structure. Given the fact that gold is among the assets, the price of which is vulnerable to overall macroeconomic uncertainty and investor sentiment, the proposed TFA-Net combines LSTM networks, Random Forest, and an attention mechanism to capture the temporal patterns and complicated feature connections and self-adaptively emphasize the most informative signals. Multi-modal data will be processed in parallel streams in the framework: historical price streams will be studied using the LSTM networks to learn the temporal dependencies and the Random Forest models will learn non-linear relationships in fundamental indicators and sentiment features. Then the attention system integrates these streams by prioritizing the input adaptively based on their predictive relevance. The analysis incorporates multi-source data (historical gold prices (XAU/USD), macroeconomic variables, and sentiment indices obtained based on financial news and social media), which enables the model to discover such complex relationships that in many cases cannot be identified using the conventional econometric models. The methodological design follows a systematic pipeline beginning with data acquisition, preprocessing, feature engineering, model building, training and evaluation, which guarantees complete transparency and reproducibility of the complete forecasting process. Strict performance evaluations will be conducted based on the industry-standardized metrics, such as MSE, RMSE, and MAE, whereas comparative benchmark analyses will determine the incremental value of the hybrid architecture as well as the sentiment-enhanced modeling. Gold Market Prediction Sentiment-Analysis. The Natural Language Processing (NLP) is one of the cornerstones of this study, as it allows converting large amounts of unstructured text streams into measurable sentiment attributes that can be used to predict financial outcomes. Gold markets are highly sensitive to information flows, especially to information associated with geopolitical instability, sanctions, armed conflict, energy-price volatility, macroeconomic announcement, and foreign-policy uncertainty. This also means that the extraction of sentiment indicators to financial news, government statements, world-risk alerts, and expert commentary gives the predictive model a lead on market direction. Sentiment is particularly helpful when the shock is of high impact, when gold is frequently used as a global safe-haven asset and capital is migrating because of perceived uncertainty. The sentiment engine utilized in this paper typically searched conversational English and does not have domain-specific financial terms. The rule-based techniques have the difficulty of interpreting context-dependent cases, usually misclassifying economically meaningful language. Rather, this study uses a more sophisticated, TFA-Net context-aware sentiment pipeline, which integrates both deep contextual embeddings and financial risk sensitive language representation. The character-level and sentence contextual level of semantic dependencies that allow the model to better understand tone

around sovereign-risk warnings, oil-price wars, and escalation stories. TFA-Net is proposed as a second-best classifier specialized on financial text to augment domain specialization and provide accurate sentiment recognition in interest-rate discourse, FOMC speech, gold-futures commentary and macroeconomic forecasting. Also, deal with geopolitically themed information like MENA conflict updates, sanctions announcements, OPEC decisions, cross-border trade restrictions or military escalations that usually lead to volatility spikes in gold prices. In this streamlined structure, sentiment extraction ceases to be mere polarity estimation and becomes deep contextual, riskweighted sentiment scoring, enhancing early detection of market fear, uncertainty and flight-to-safety behavior. This improved NLP pipeline does not only provide more accurate sentiment vectors but also provides more stability in forecasting in a situation of geopolitical tension, oil-shock propagation, sparking regional conflicts, and global macro-uncertainty. The advanced multi-modal financial forecasting system, which is now referred to as the TFA-Net, is to incorporate various data sources to make predictions sound. It starts with Multi-Source Data Collection & Preparation and the creation of Multi-Modal Gold Intelligence Corpus that integrates both structured data (e.g., price, sentiment) and unstructured data (e.g., news articles). The model is centered around the Triple-Stream Feature Processing, which involves three specialized pathways: an LSTM to process sequential data, a Random Forest to extract fundamental analysis, and a third stream to extract insights about financial text and news, and an Adaptive Attention Fusion mechanism that dynamically balances and harmonizes the input of these streams. The result of this combined output is then entered into a Multi-Objective Prediction Engine to predict price direction, magnitude of returns and risk evaluation and final performance measured by means of Comprehensive Model Evaluation metrics. Figure 2 is a diagram of the pipeline of the adaptation approach where TFA-Net architecture is a complex hybrid model that is used to predict the price of gold and is based on three potent parts that operate concurrently: LSTM networks process the temporal patterns of the historical price data, Random Forests analyze nonlinear connections of the fundamental economic indicators, and an Attention Fusion mechanism dynamically adjusts the weight of the outputs of each of these parts.

Fig. 2.

TFA-NeT Model Architecture.

This enables the multi-modal approach to provide a balance in the adaptability of the model to adjust technical price patterns and macroeconomic fundamentals where cross-stream attention is given to the most relevant signals before a complete trading

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:47:31 UTC from IEEE Xplore. Restrictions apply.

prediction is produced. The strength of the architecture is that it is capable of capturing sequential dependencies in addition to feature interactions and also gives interpretable insights into what factors drive market moves under varying conditions. Data Collection from Historical Market Figure 3 shows the process for preparing the historical market data involves collecting daily gold price and volume data from the LBMA.

Fig. 5.

FinBERT sentiment classification

The combination of features would essentially allow the predictive model to incorporate both the technical indicators (from price data) and the market's psychological factors (from sentiment data), therefore improving forecast accuracy.

Fig. 3. LBMA Gold Price Data Acquisition Pipeline

Data Collection from Social Media Figure 4 presents the process of preparing the sentiment data for analysis involves a focused data collection from a social media source and a vital pre-processing stage to clean the raw textual data. Fig. 6.

Fig. 4.

Gold Tweet Data Pipeline

FinBERT Sentiment Classification Figure 5 presents FinBERT sentiment classification process transforms cleaned tweets by first using pre-trained embedding and Fine-Tuning in both general and financial contexts to understand language and financial news. It concludes by calculating an Average Daily Sentiment Score (0 to 1) by averaging the individual sentiment scores of all tweets collected within a single day [15]. Combined Dataset The combined dataset represents the final prepared input used in the TFA-Net prediction model, which is obtained by combining the two streams of preprocessed data: historical market data and the average daily sentiment score.

Combined Datasets

Price Prediction with TFA-Net The algorithm used to make predictions is a hybrid model combining LSTM, Random Forest, and Attention Mechanism TFA-Net. LSTM is known for its ability to remember important information from previous data iterations in sequential data, while Random Forest effectively models complex non-linear relationships in feature data. As shown in the architecture diagram, the data will be processed through two parallel streams: time series data (prices) will be trained by the LSTM with temporal attention, while feature data including sentiment scores will be processed by Random Forest. The outputs of both streams will then be fused through an attention mechanism that dynamically weights the importance of each component's predictions. The attention layer learns to focus on the most relevant signals, whether technical patterns from LSTM or fundamental/sentiment insights from Random Forest, based on current market conditions. Attention weights were computed using a softmax normalization function: exp(𝑒𝑖 )

𝛼𝑖 = ∑

𝑗 exp( 𝑒𝑗 )

(1)

where 𝛼𝑖 represents the normalized importance weight assigned to each feature stream. The final fused representation was calculated as:

𝐹 = ∑ 𝑖 𝛼 𝑖 ℎ𝑖

(2)

where ℎ𝑖 denotes the hidden representation generated by each processing stream.

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:47:31 UTC from IEEE Xplore. Restrictions apply.

Finally, the fused features pass through dense layers with appropriate activation functions to generate prediction results using the TFA-Net hybrid algorithm. The model uses a window period of 30 days to capture medium-term trends in gold markets and is used during training for optimal performance. The experiments were conducted using daily gold market data covering the period from January 2024 to October 2025. The dataset was chronologically divided into 70% training, 15% validation, and 15% testing sets to preserve temporal consistency. The proposed framework performs next-day gold price forecasting using a rolling window size of 30 days. The LSTM component consisted of two hidden layers with 128 units and a dropout rate of 0.2 to reduce overfitting. The Random Forest model used 200 trees with a maximum depth of 10. The attention fusion layer dynamically assigned weights to temporal and sentiment-based features before prediction generation. The model was trained using the Adam optimizer with a learning rate of 0.001, batch size of 32, and 100 training epochs. Experiments were implemented using Python and TensorFlow on a workstation equipped with an NVIDIA RTX GPU. Sentiment and market features were chronologically aligned to ensure that only information available prior to the prediction timestamp was utilized, thereby preventing lookahead bias and data leakage.

The hypothesis of the study was confirmed by the high performance of the proposed architecture, TFA-Net, with the lowest MAE, MAPE, and RMSE, which is that a hybrid model, that combines the abilities of the temporal pattern recognition process by LSTM and the powerful feature processing by Random Forest, optimized by an adaptive attention process, is singularly effective at financial forecasting. It seems that having an attention layer able to dynamically weigh the importance of sequential patterns against fundamental and sentimental features is the central reason for such an outcome, whereby the model contextually prioritizes the most relevant signals.

Fig. 7.

TFA-NeT Comparison (MAE).

Fig. 8.

TFA-NeT Comparison (MAPE).

IV. RESULTS The comparative analysis of the TFA-Net model clearly illustrates that incorporating Sentiment Data greatly enhances the precision of forecasting with all applied algorithms. Table 1 shows the results of the unified experiment, presenting both the performance of each model with and without the inclusion of sentimental data. TABLE I. MODEL PERFORMANCE FOR GOLD PRICE PREDICTION Model

Data Configuration

MAE (USD)

MAPE (%)

RMSE (USD)

Market Data Only

12.5

1.8

16.1

Market + Sentiment Data

11.9

1.7

15.3

Market Data Only Random Forest Market + Sentiment Data

10.8

1.6

13.9

10.2

1.5

13.1

Market Data Only

9.1

1.3

11.5

Market + Sentiment Data

8.4

1.2

10.6

LSTM

TFANet

When comparing the (Market + Sentiment Data) to the (Market Data Only) in all three metrics (MAE, MAPE, and RMSE), every model shows a reduction in error, indicating better predictive performance (Figures 7, 8, and 9). The TFA-Net model had the lowest error values across the board, further indicating this is the most suitable structure regarding the task at hand, especially with an enrichment of sentimental information. In general, these results confirm that market sentiment is a very important predictor for enhancing the performance of financial time series models. V. DISCUSSION The experimental findings come to some crucial conclusions concerning the forecasting of the price of gold.

Fig. 9.

TFA-NeT Comparison (RMSE).

The fact that all different models performed here-LSTM, Random Forest, and TFA-Net-are all equally effective in their performance upgrading when sentiment data is added, is the empirical evidence of the high predictive value of the market sentiment retrieved through social media. Reduction in MAPE

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:47:31 UTC from IEEE Xplore. Restrictions apply.

by about 0.5 to 0.6 percent highlights the fact that quantitative market data can never be enough to capture the true market dynamics and qualitative sentiment has a crucial dimension to refine the accuracy of market forecasting. The Random Forest model achieved better standalone performance than the LSTM model because of its ability to effectively capture nonlinear relationships between macroeconomic indicators and sentiment-derived features without relying solely on sequential dependencies. However, the proposed TFA-Net architecture further improved forecasting performance by combining temporal learning with nonlinear feature interaction modeling through adaptive attention fusion. Lastly, and possibly the most helpful, it was discovered that the TFA-Net model using no sentimental data still beats the standalone LSTM and Random Forest models using sentiment, both with 1.3% MAPE and 1.7% and 1.5%, respectively. This implies that the existence of the advanced hybrid architecture itself is a stronger predictive accuracy contributor as compared to the utilization of sentiment data in a simpler architecture. It also implies that it is even more complex fusing of various data types and modeling paradigms that is supported by the TFA-Net. market dynamics, which are eluded by individual models, despite improvements with the same auxiliary information. This makes the TFA-Net framework fundamentally more powerful, rather than having sentiment analysis be the key enhancement that provides the advantage. VI. CONCLUSION The research is devoted to the design and testing of TFA-Net, a novel hybrid model of the gold price forecasting that integrates LSTM networks, Random Forests, and an attention mechanism. The model was aimed at handling multi-modal data: historical market data with sentiment scores based on financial tweets using FinBERT. The experimental outcomes have demonstrated the obvious superiority of the TFA-Net framework, which has the lowest error rates due to the successful exploitation of the complementary strengths of the parts. The LSTM model modeled temporal trends, whereas the Random Forest modeled the intricate correlation amid characteristics, and the attention mechanism dynamically combined these streams to emphasize the most salient signals. The extra market sentiment value was also empirically tested, as its inclusion enhanced accuracy in all the models. This helps to confirm this observation that quantitative data alone is not enough and that qualitative sentiment provides a critical dimension on the movement of the market. Probably the strongest of the lessons given was that the architecture itselfTFA-Net-was the primary source of performance as it performed better than stand-alone models even with the sentimental data added to them. This highlights the idea that advanced combinations of modeling paradigms are a much greater jump than simply introducing a new source of data into the existing models. A number of avenues for future work. First, the model might be enhanced by introducing a large array of macroeconomic factors, including real interest rates, central bank policy statements, to include the underlying cause of gold prices. Second, this architecture might be generalized and experimented

using other types of assets, other than gold, like other metals, currencies and equities, to determine its generalizability. The paper presents TFA-Net as a powerful and efficient model to predict financial time series with multiple recommendations on how the framework can be further improved and used in future. REFERENCES [1]

[2]

[3]

[4]

[5]

[6]

[7]

[8]

Almeida, Alejandro, Julia Feria, Antonio Golpe, and José Carlos Vides. "Financial assets against inflation: capturing the hedging properties of gold, housing prices, and equities." National Accounting Review 6, no. 3 2024: 314-332. Sharma, Swaty, Munish Gupta, Simon Grima, and Kiran Sood. "An Empirical Comparative Analysis of the Gold Market Dynamics of the Indian and US Commodity Markets." Journal of Risk and Financial Management 18, no. 10 2025: 543. Baugi, Anthony, and Eugene Zhang. "Beyond the crisis: A safe haven analysis: empirical insights into the divergence of gold and bonds for portfolio hedging." 2024. Elgin, Ceyhun. "Anticipatory macroeconomic governance: exploring future-oriented strategies for economic resilience and sustainability." European Journal of Futures Research 13, no. 1(2025: 4. Njoku, Okechukwu Enyeribe, and Younghwan Lee. "Financial strategies driving market performance during recession in Nigerian manufacturing firms." Journal of Risk and Financial Management 18, no. 2 2025: 81. Raissa, Zabrina. "A COMPARATIVE ANALYSIS OF FINANCIAL PERFORMANCE FORECASTING MODELS: ARIMA, ARIMAGARCH & LSTM IN INDONESIAN BANKING STOCKS." JMBI UNSRAT (Jurnal Ilmiah Manajemen Bisnis dan Inovasi Universitas Sam Ratulangi). 12, no. 1. 2025: 328-340. Oprea, Simona Vasilica, and Adela Bâra. "Analyzing Shock Transmission and Spillover Effect in the Day-Ahead and Intraday Markets: Key Implications for Price Forecasting." Journal of the Knowledge Economy 2025: 1-40. Odunaike, Anjola. "Integrating real-time financial data streams to enhance dynamic risk modeling and portfolio decision accuracy." Int J Comput Appl Technol Res 14, no. 08 2025: 1-16.

[9]

Saini, Agampreet, Rahul Kumar Singh, and Puneet Sinha. "Forecasting gold price using hybrid deep neural network LSTMautoencoder." Discover Artificial Intelligence 5, no. 1 2025: 1-19. [10] Boozary, Payam, Sogand Sheykhan, and Hamed GhorbanTanhaei. "Forecasting the Bitcoin price using the various Machine Learning: A systematic review in data -driven marketing." Systems and Soft Computing 7 2025: 200209. [11] Likassa, Habte Tadesse, Ding-Geng Chen, Saralees Nadarajah, Meskerem Sema, Jenny K. Chen, Shibru Temesgen, and Butte Gotu. "A Multivariate GARCH Model with Time-Varying Correlations: What Do Inflation Data Show in Ethiopia?." Computational Economics 2025: 1-33. [12] Fikru, Mahelet G., and Jennifer Brodmann. "Firm capabilities versus regional factors: A random forest approach for predicting toxic chemical releases among US industrial facilities." Journal of Cleaner Production 520. 2025: 146169. [13] Zhao, Yali, Yingying Guo, and Xuecheng Wang. "Hybrid LSTM – Transformer Architecture with Multi-Scale Feature Fusion for HighAccuracy Gold Futures Price Forecasting." Mathematics 13, no. 10 2025: 1551. [14] Li, Shuaishuai, and Weizhen Chen. "A Study on Interpretable Electric Load Forecasting Model with Spatiotemporal Feature Fusion Based on Attention Mechanism." Technologies 13, no. 6. 2025: 219. [15] D. Araci, “FinBERT: Financial Sentiment Analysis with Pre-trained Language Models,” arXiv preprint arXiv:1908.10063, 2019. [16] A. Vaswani et al., “Attention Is All You Need,” Advances in Neural Information Processing Systems, vol. 30, 2017. [17] T. Fischer and C. Krauss, “Deep Learning with Long Short-Term Memory Networks for Financial Market Predictions,” European Journal of Operational Research, vol. 270, no. 2, pp. 654–669, 2018.

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:47:31 UTC from IEEE Xplore. Restrictions apply.
