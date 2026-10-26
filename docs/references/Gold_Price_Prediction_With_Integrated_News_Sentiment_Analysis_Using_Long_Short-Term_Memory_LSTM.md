2025 2nd Beyond Technology Summit on Informatics International Conference (BTS-I2C) | 979-8-3315-7521-2/25/$31.00 ©2025 IEEE | DOI: 10.1109/BTS-I2C67944.2025.11399462

2025 2nd Beyond Technology Summit on Informatics International Conference (BTS-I2C)

Gold Price Prediction With Integrated News Sentiment Analysis Using Long Short-Term Memory (LSTM) Tia Daniati

Putu Harry Gunawan

Indwiarti

School of Computing Telkom University Bandung, Indonesia tiadaniati@student.telkomuniversity.ac.id

School of Computing Telkom University Bandung, Indonesia phgunawan@telkomuniversity.ac.id

School of Computing Telkom University Bandung, Indonesia indwiarti@telkomuniversity.ac.id

Abstract—Forecasting gold prices is crucial for investors, enabling them to determine the optimal timing for investment and to understand market trends. Various deep learning methods have been employed for this purpose using historical price data. This research employs an LSTM model to forecast gold prices by integrating features derived from news sentiment analysis. Sentiment analysis is conducted through text mining techniques using the IndoBERT model. The resulting sentiment score, based on the polarity and keywords in daily gold news, is designed to represent market trends. LSTM is particularly effective at recognizing complex and varied patterns within time-series data. This study compared models for forecasting gold prices, such as a base case that relies solely on historical data and scenarios that integrate sentiment features over specific periods. This comparative analysis aimed to identify the optimal predictive model. The findings indicate that incorporating sentiment information at a lag of t − 2 yields superior performance compared to the other predicted scenarios. More precisely, this model attained a Mean Absolute Percentage Error (MAPE) of 1.51% and a Root Mean Squared Error (RMSE) of $60.92. These findings confirm that sentiment scores significantly influence gold price predictions and enhance the predictive capability of the LSTM model. Index Terms—gold price prediction, sentiment analysis, long short-term memory (LSTM), IndoBERT

I. I NTRODUCTION Gold is a prominent precious metal commodity that serves as a popular investment vehicle and a financial asset among the public. Its value is known to mitigate inflationary fluctuations and remain resilient amidst economic uncertainty, which is often triggered by factors such as global economic crises, stock market indices, crude oil prices, high demand from central banks, the US dollar exchange rate, and shifts in monetary policy [1] [2]. This characteristic demonstrates gold’s capacity to serve as a safe haven and hedging asset, which increases investor interest in mitigating risk exposure. Consequently, gold has long been traded in international markets, acting as a traditional hedge against inflation [1]. Gold is traded in a variety of forms, including physical bullion, Exchange-Traded Funds (ETF), and derivatives [3]. Gold prices are subject to rapid and significant volatility, driven by a combination of factors such as geopolitical events, WTI crude oil prices (CL), silver prices (SI), the GSCI commodity index, news sentiment, and currency exchange rates [4] [5].

Gold price fluctuations have a significant influence on the economy and pose risks to financial markets and investor decisions [6]. Precise forecasting of gold prices is important for helping investors identify the most appropriate time to invest by considering gold price trends. In the current era of technological advancement, there are many methods capable of handling time series data and can be used to predict gold prices. Time series prediction methods encompass both traditional statistical approaches and modern machine learning and deep learning techniques. The ARIMA model is effective in making forecasts for linear time series data because it can capture the autocorrelation structure in time series data [7]. However, this model has limitations in handling complex and nonlinear time series data like gold prices, so the model requires differentiation and parameter tuning [8]. Another traditional model is linear regression, which is capable of modeling variables that influence gold prices, but it struggles to characterize more complex nonlinear relationships. The GARCH model, which can depict the dynamics of gold price volatility to explore long-term relationships, can be more effective, but it frequently fails when confronted with highly fluctuating and nonlinear financial data [8]. Machine learning methods are capable of predicting gold prices more accurately and effectively than traditional methods. Research by Yuan et al. demonstrates that gold price prediction employing genetic algorithm optimization with the LS-SVR model integrated with market sentiment analysis exhibits high accuracy [1]. However, the nonlinear nature of gold prices necessitates deep learning methods that learn high-level features from data through multilayer neural network structures, thereby enabling high-accuracy predictions. The Long Short-Term Memory (LSTM) model can effectively process time series data that exhibit long-term and complex correlation structures [9]. According to the findings of Dalimunthe et al., the LSTM model has proven capable of predicting gold prices, with a Mean Absolute Error (MAE) of 19.81 and a Mean Absolute Percentage Error (MAPE) of 0.83%. This indicates that the predictions exhibit sufficient accuracy and closeness to the actual values [10]. The GRU model integrates the primary

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:48:45 UTC from IEEE Xplore. Restrictions apply.

979-8-3315-7521-2/25/$31.00 ©2025 IEEE

982

LSTM gates (update and reset gates), thereby rendering the training process more efficient and the architecture simpler. The study by Sudiatmika et al. demonstrates that gold price predictions utilizing the GRU model yield lower error rates compared to LSTM, with an MSE of 337.70, an MAE of 14.05, and an R² of 0.9327 [11]. This demonstrates that deep learning methods are highly suitable for gold price prediction, owing to superior accuracy and the capability to handle nonlinear and complex time series data. The LSTM model dominates among these methods due to its gating mechanism comprising the forget, input, and output gates. This mechanism allows LSTM to selectively preserve or remove information across long sequences and mitigates the vanishing gradient issue commonly found in conventional recurrent neural networks. As a result, LSTM is effectively modeling long-term patterns in gold price fluctuations, which are influenced by factors such as geopolitical events, economic cycles, and market sentiment. Therefore, this research utilizes the LSTM model with integrated market sentiment or news analysis relevant to gold prices to optimize prediction accuracy, which can assist investors in decisionmaking. II. M ETHODOLOGY A. Framework for Gold Price Prediction with Integrated News Sentiment Analysis

The proposed methodological steps for predicting gold prices with the integration of news sentiment analysis using the LSTM model are as follows: 1) Data Collection: The historical gold price data was collected from the official financial data source, Yahoo Finance, for the period from January 02, 2025, to September 30, 2025. This dataset encompasses daily closing prices of gold, which constitute the primary variable for our prediction. Additionally, news data related to gold prices is acquired from the official CNBC Indonesia website, for the period from December 30, 2024, to September 30, 2025. Table I presents examples of the gold price data utilized in this study. TABLE I G OLD P RICE DATA Date 02/01/2025 03/01/2025 06/01/2025 : 30/09/2025

Open 2633 2658.7 2645.5 : 3827.5

High 2663.1 2663.1 2647 : 3865.5

Low 2633 2641.8 2617.3 : 3793.4

Close 2658.9 2645 2638.4 : 3840.8

2) Exploratory Data Analysis (EDA): Data exploration is conducted to understand and identify the characteristics, structure, patterns, trends, and distribution of gold price data. The understanding of gold price movement patterns and trends is visualized through the gold price plot shown in Figure 2.

Fig. 2. Gold Price Plot

Fig. 1. Flowchart of the Gold Price Prediction Process

Based on the plot, gold prices exhibit fluctuations and show a significant surge in April. However, overall, the plot indicates a notable upward trend in gold price movements. 3) Text Preprocessing: Text preprocessing for the news data is conducted through several steps, including converting all text to lowercase (case folding), cleaning the text by removing extra spaces, punctuation marks, URLs, symbols, and special characters (punctuation removal), eliminating irrelevant or insignificant words (stopword removal), and transforming each word into tokens or subwords (tokenization). Afterward, the labeling process is carried out automatically using a pre-trained IndoBERT model to ensure more accurate tokenization. Additionally, the K-Means clustering method is applied to automatically assign labels to data that lack initial annotations.

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:48:45 UTC from IEEE Xplore. Restrictions apply.

983

4) Sentiment Analisys using The IndoBERT Model: Sentiment analysis is conducted on the news data after they have undergone text preprocessing and initial labeling. The dataset is divided into three portions, with 70% for training, 15% for validation, and 15% for testing. It is then employed to train and fine-tune the IndoBERT model, specifically the IndoBERT-base-p1 variant. The fine-tuned model is subsequently used to assign sentiment labels to each piece of processed news data. The sentiment analysis produces three categories, namely positive, negative, and neutral. Each sentiment category is accompanied by a confidence score, and this score is subsequently used as an additional feature in the gold price prediction model. 5) Integrate Sentiment Scores and Gold Price Data: Data integration was conducted by aligning gold prices with news publication dates. The integration process employs a timelag approach to examine the influence of the previous day’s sentiment on gold prices. Under this scheme, news sentiment data collected on market holidays is combined with sentiment from the immediately preceding trading day to forecast gold price movements upon market reopening. 6) Data Preprocessing: The dataset is allocated such that 80% is used for training and 20% for testing. The details of the data split are presented in Table II. After the split, each feature is normalized using min–max scaling so that its values fall within the range of 0 to 1. The time step used is 14

during the prediction phase. For each model configuration, the evaluation results were carefully documented, and a grid search procedure was used to select the best-performing model according to these metrics. This systematic process is instrumental in identifying the optimal predictive model within the context of this study. B. Long Short-Term Memory (LSTM) The LSTM model represents a variant of the Recurrent Neural Network (RNN) that utilizes a gating mechanism to address the vanishing and exploding gradient problems that arise in RNN architectures [12]. It is also designed to overcome training challenges associated with long input sequences and to effectively retain memory over time [13]. The LSTM models have memory cells to store information for long periods [9]. At each time step, the LSTM cell processes three types of information such as the current input data, the short-term memory (hidden state) from the previous cell, and the long-term memory (cell state) [14]. Figure 3 shows the architecture of the LSTM model.

TABLE II S PLIT DATASET Data Train Test

Start 2025-01-02 2025-08-07

End 2025-08-06 2025-09-30

Rows 150 38

Fig. 3. Architecture of LSTM model

days which indicates that the model takes data from the last 14 days as input to forecast values for the next period. This time window is used to capture recent trends and relevant patterns within the time series. 7) Implement LSTM Model: The implementation of the LSTM model for gold price prediction was carried out under three scenarios. These include a model without sentiment features integration, a model with sentiment features integration at time step t − 1, and a model with sentiment features integration at time step t − 2, where t refers to the timestamp of the gold price. Each training scenario involved configuring specific hyperparameters to identify the most effective predictive model. The hyperparameters employed in the LSTM model are detailed in Table III. TABLE III H YPERPARAMETER T UNING Parameter Neuron Epoch Batch size Optimizers

Value 32 50, 60, and 100 16 and 32 Adam and RMSprop

The forget gate (ft ), input gate (it ), and output gate (ot ) are the three primary gates that govern the LSTM architecture [15]. The forget gate (ft ) is crucial when deciding which information from the cell state should be kept or destroyed. The equation for forget gate is as follows: ft = σ(Wf xt + Uf ht−1 + bf )

(1)

where σ is the sigmoid activation function, Wf is the input weight matrix, Uf refers to the weight matrix for the hidden state, ht−1 is the previous hidden state, xt is the input at time step t, and bf is the bias term for the forget gate. The input gate (it ) is responsible for determining which new information will be stored in the cell state. The input gate consists of two layers, the first layer uses a sigmoid activation function to update the associated information, and the second layer uses the same function to decide which new vectors should be added to the memory cells. The equation for input gate is as follows: it = σ (Wi xt + Ui ht−1 + bi )

(2)

C̄t = tanh(Wc xt + Uc ht−1 + bc )

(3)

and

8) Model Evaluation: The LSTM model was evaluated using the Mean Absolute Percentage Error (MAPE) and Root Mean Square Error (RMSE) evaluation metrics. These metrics help determine the extent of the errors generated by the model

where Wi represents the input weight matrix, Ui for the hidden state weight matrix, bi constitutes the input gate’s bias, C̄t for the candidate cell state, tanh for the function

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:48:45 UTC from IEEE Xplore. Restrictions apply.

984

of tanh activation, Wc represents the input weight matrix, Uc signifies the hidden state weight matrix, and bc constitutes the bias for the candidate state. The element-wise sum-shutdown of the input gate and forget gate outputs creates the cell state (Ct ). The cell state is then transferred to the next cell. The output gate will make use of the new cell state. The equation for cell state is as follows: Ct = ft ∗ Ct−1 + it ∗ C̄t

(4)

where Ct−1 represents the cell state at the previous step. The output gate (ot ) functions by processing the current input, the previous hidden state, and the newly calculated cell state to produce a new hidden state that will be propagated to the next time step. The output gate consists of two layers. The first layer uses the sigmoid activation function to determine which information in the memory cell will be output. The second layer integrates the updated cell state value into the memory cell using the tanh activation function. The equation for output gate is as follows: ot = σ (Wo xt + Uo ht−1 + bo )

(5)

ht = ot ∗ tanh(Ct )

(6)

and

where Wo represents the input weight matrix, Uo represents the hidden state weight matrix, bo represents the output gate bias, ht represents the hidden state at time t, and tanh(Ct ) represents the cell state activated using the tanh function. In the LSTM architecture, the hidden state serves as the main output of the LSTM at time t. This value emerges from the combination of the primary gate sequence (forget gate, input gate, and output gate) with the cell state (Ct ), allowing the LSTM to preserve essential information and eliminate unnecessary information [15]. C. IndoBERT IndoBERT is an extension of the BERT (Bidirectional Encoder Representations from Transformers) model that incorporates a self-attention mechanism, which integrates multiple word vectors as input and applies cross-attention bidirectionally between two sentences [16]. IndoBERT, a variation of BERT specifically designed for the Indonesian language, has shown encouraging outcomes in Indonesian language situations [17]. Specifically, it was trained on a corpus of over 220 million Indonesian words and produced utilizing Indonesian-language datasets like INDOLEM. The training data was sourced from major channels, including Indonesian Wikipedia, news articles, and Indonesian web corpora [18]. D. Evaluation of Metrics In gold price prediction studies, model performance evaluation is crucial to ensure the selected model produces accurate results. This study uses Mean Absolute Percentage Error (MAPE) and Root Mean Square Error (RMSE) as LSTM model evaluation metrics.

An evaluation metric called MAPE measures the proportion of error between the predicted value and the actual data in percentage units [19]. n

MAPE =

1 X Yi − Ŷi × 100% n i=1 Yi

(7)

Additionally, the RMSE evaluation metric measures a model’s prediction error by calculating the square root of the average of the squared differences between actual and predicted values. v u n u1 X RMSE = t (Yi − Ŷi )2 (8) n i=1 where n is the number of observations, Yi is the actual value of the i-th data point, and Ŷi is the predicted value of the i-th data point. Therefore, a model with lower RMSE and MAPE values, indicate that the model is more effective in predicting [20]. III. R ESULT A ND A NALYSIS The IndoBERT model, which had undergone fine-tuning, achieved an accuracy of 89.08%, a precision of 0.8970, recall of 0.8908, and F1-score of 0.8902 on the test data. These results indicate that the model is capable and accurate classify sentiment, exhibits low misclassification rates across all classes, and successfully predicts the majority of test instances. Moreover, the balanced precision and recall values demonstrate that the model performs consistently in distinguishing the three sentiments classes. The application of the model produces positive, negative, and neutral sentiment labels along with confidence scores for each news item. The experimental results of this study focus on comparing the performance of the Long-Term Memory (LSTM) model in forecasting gold prices in scenarios with and without the integration of sentiment features as a factor in gold price movements. The model was trained under three specific scenarios, including a prediction model without a sentiment feature, one with a t−1 lagged sentiment feature, and another with a t − 2 lagged sentiment feature. To find the optimal model, each scenario is trained using various hyperparameter configurations presented in Table III. Figures 4, Figure 5, and Figure 6 show the predicted gold price visualizations. Based on these visualizations, the gold price trend shows a consistent upward pattern. Furthermore, the integration of the lagged t − 2 news sentiment feature as an additional input variable in the LSTM model has proven to increase prediction accuracy. This is indicated by the relatively small deviation between the predicted values and the actual data, suggesting that the model effectively captures market dynamics more representatively. The Mean Absolute Percentage Error (MAPE) and Root Mean Squared Error (RMSE) measures were then used to quantitatively assess the model’s performance on the test dataset. The evaluation results are presented in the following Table IV. Based on Table IV, which shows the model’s performance on the test data, the gold price prediction model that integrates

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:48:45 UTC from IEEE Xplore. Restrictions apply.

985

Fig. 4. Gold price prediction without sentiment using the RMSprop optimizer, 100 epochs, and a batch size of 16

Fig. 5. Gold price prediction with sentiment (t-1) using the RMSprop optimizer, 100 epochs, and a batch size of 32

the sentiment feature with a lag of 2 achieves the lowest MAPE and RMSE values. Mean Absolute Percentage Error (MAPE) and Root Mean Square Error (RMSE), at 1.51% and $60.92, respectively. This MAPE value of 1.51% is lower compared to baseline models such as ARIMA, which recorded a MAPE of 11.9% and an RMSE of 493.32; Naive, which obtained a MAPE of 11.89% and an RMSE of 492.88; and KNN, which resulted in a MAPE of 13.61% and an RMSE of 541.81, based on previous research [21]. This indicates the significance that this model possesses superior prediction accuracy, with an average error of only 1.51% on the test data, signifying a very low error rate and suitability for practical applications in forecasting the highly volatile gold prices. Therefore, the specific LSTM configuration trained on gold closing prices and lagged sentiment scores with a lag of 2, utilizing 32 neurons, 100 epochs, the RMSprop optimizer, and a batch size of 32, represents the optimal model for forecasting future gold prices compared to other tested variations. Figure 6 shows minimal deviation between the predictions and the actual values. The low evaluation errors further confirm that news sentiment and market dynamics contribute to improving the accuracy of gold price prediction. This study has several limitations. The dataset size is limited to a 9-month period. Given that the news dataset is in Indonesian, IndoBERT was employed for sentiment analysis due to its suitability for processing Indonesian text, and its application remains relatively rare. The prediction method only uses LSTM with variations in hyperparameter tuning, without including an attention mechanism to optimize performance. Nevertheless, this study provides valuable insights into gold price prediction by integrating sentiment analysis as a factor influencing gold price movements. Future research is recommended to use a larger dataset and alternative methodologies to validate these findings. As well as recommended to use other additional economic factors influencing gold price fluctuations, such as currency exchange rates and crude oil prices. IV. C ONCLUSION

Fig. 6. Gold price prediction with sentiment (t-2) using the RMSprop optimizer, 100 epochs, and a batch size of 32

TABLE IV E VALUATION M ETRICS FOR LSTM M ODEL

Scenario Without sentiment With sentiment (t-1) With sentiment (t-2)

MAPE Test 1.91% 1.50% 1.51%

RMSE Test 81.83 62.27 60.92

This study successfully validates the initial hypothesis that integrating news sentiment analysis can enhance the accuracy of gold price predictions. The news sentiment analysis process, utilizing a fine-tuned IndoBERT model, generates sentiment scores as input for gold price predictions. Based on a comprehensive evaluation across various predictive model scenarios, it is concluded that the LSTM model with integrated lag-2 sentiment analysis is the optimal model for forecasting gold prices, achieving a MAPE of 1.51% and an RMSE of 60.92 USD per troy ounce. This is attributed to its superior performance, marked by the lowest error rates compared to baseline models that rely solely on historical gold prices. Furthermore, the prediction patterns closely follow the actual data patterns, with predicted values not significantly deviating from the actual data. These findings indicate a significant correlation between gold prices and news sentiment. Moreover, sentiment has proven to influence the improvement of LSTM model accuracy for gold price forecasting. Thus,

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:48:45 UTC from IEEE Xplore. Restrictions apply.

986

gold price movements are not only driven by factors such as oil prices, geopolitical events, and inflation, but are also significantly influenced by market sentiment, which can be effectively extracted from news reports. Future research is encouraged to use larger datasets, alternative methodologies, and additional economic factors such as exchange rates and crude oil prices to further validate and strengthen these findings.

[20] X. Wen and W. Li, “Time series prediction based on lstm-attention-lstm model,” IEEE access, vol. 11, pp. 48 322–48 331, 2023. [21] M. Ahmad, S. Khan, R. W. Ahmad, and A. A. Rehman, “Comparative analysis of statistical and machine learning models for gold price prediction,” Journal of Media Horizons, vol. 6, no. 4, pp. 50–65, 2025.

R EFERENCES [1] F.-C. Yuan, C.-H. Lee, and C. Chiu, “Using market sentiment analysis and genetic algorithm-based least squares support vector regression to predict gold prices,” International Journal of Computational Intelligence Systems, vol. 13, no. 1, pp. 234–246, 2020. [2] L. Lili and D. Chengmei, “Research of the influence of macroeconomic factors on the price of gold,” Procedia Computer Science, vol. 17, pp. 737–743, 2013. [3] G. Taneva-Angelova, S. Raychev, and G. Ilieva, “Gold price prediction through fusion of financial, economic and sentiment factors,” 2025. [4] P. Hajek and J. Novotny, “Fuzzy rule-based prediction of gold prices using news affect,” Expert Systems with Applications, vol. 193, p. 116487, 2022. [5] W. Gong, “Research on gold price forecasting based on lstm and linear regression,” in SHS Web of Conferences, vol. 181. EDP Sciences, 2024, p. 02005. [6] X. Chang, “Gold price inflation and its implications for financial markets: Strategies for mitigation,” in Proceedings of the 8th International Conference on Economic Management and Green Development, 2024. [7] S. Khan, “Arima model for accurate time series stocks forecasting,” International Journal of Advanced Computer Science and Applications, 2020. [8] B. Xie, “Gold price forecast: A summary of the integration of economic factors and calculation methods.” [9] M. Krichen and A. Mihoub, “Long short-term memory networks: A comprehensive survey,” AI, vol. 6, no. 9, p. 215, 2025. [10] R. A. Dalimunthe, R. T. Adek, and C. Agusniar, “Gold price prediction using long-short term memory algorithm based on web application,” International Journal of Engineering, Science and Information Technology, vol. 5, no. 1, pp. 329–339, 2025, published January 14, 2025. [Online]. Available: http://ijesty.org/index.php/ijesty [11] I. P. G. A. Sudiatmika and I. M. A. W. Putra, “Comparison of lstm and gru models performance in forecasting gold prices: A case study using historical data from yahoo finance,” ARRUS Journal of Engineering and Technology, vol. 4, no. 1, pp. 157–165, 2024. [12] M. Salim and A. Djunaidy, “Development of a cnn-lstm approach with images as time-series data representation for predicting gold prices,” Procedia Computer Science, vol. 234, pp. 333–340, 2024. [13] N. Chen, “Exploring the development and application of lstm variants,” Applied and Computational Engineering, vol. 53, no. 1, pp. 103–107, 2024. [14] R. Bolboacă and P. Haller, “Performance analysis of long short-term memory predictive neural networks on time series data,” Mathematics, vol. 11, no. 6, p. 1432, 2023. [15] P. V. Madhavan, S. Shahgaldi, and X. Li, “Long short-term memory time series modelling of pressure valves for hydrogen-powered vehicles and infrastructure,” International Journal of Hydrogen Energy, vol. 124, pp. 67–83, 2025. [16] I. Daqiqil, H. Saputra, S. Syamsudhuha, R. Kurniawan, and Y. Andriyani, “Sentiment analysis of student evaluation feedback using transformer-based language models,” Indonesian Journal of Electrical Engineering and Computer Science, vol. 36, no. 2, pp. 1127–1139, 2024. [17] R. I. Perwira, V. A. Permadi, D. I. Purnamasari, R. P. Agusdin et al., “Domain-specific fine-tuning of indobert for aspect-based sentiment analysis in indonesian travel user-generated content,” Journal of Information Systems Engineering and Business Intelligence, vol. 11, no. 1, pp. 30–40, 2025. [18] F. Koto, A. Rahimi, J. H. Lau, and T. Baldwin, “Indolem and indobert: A benchmark dataset and pre-trained language model for indonesian nlp,” arXiv preprint arXiv:2011.00677, 2020. [19] D. Chicco, M. J. Warrens, and G. Jurman, “The coefficient of determination r-squared is more informative than smape, mae, mape, mse and rmse in regression analysis evaluation,” Peerj computer science, vol. 7, p. e623, 2021.

Authorized licensed use limited to: Japan Advanced Institute of Science and Tech. Downloaded on October 11,2026 at 09:48:45 UTC from IEEE Xplore. Restrictions apply.

987
