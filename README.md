# Zomato Hyderabad: Restaurant Segmentation & GenAI Insights

End-to-end unsupervised machine learning project that groups 100 Hyderabad restaurants into 10 business-meaningful segments using K-Means and Hierarchical clustering. It covers data cleaning, EDA, feature engineering, PCA, train/test validation, MLflow experiment tracking, Gemini-generated segment analysis, and an interactive Streamlit dashboard.

**Type:** Clustering (Unsupervised) · **Live app:** https://zomato-clustering-segmentation-n5ztybxeqf8uot8mcrgubc.streamlit.app/ · **Report:** https://docs.google.com/document/d/1NZ-kvB2otC3Ypol4sb-JFpoeA8TSZuiOG1bR0h9PsF8/edit?usp=sharing · **Video:** [add link] · **Dataset:** Kaggle, Zomato Restaurant Clustering and Sentiment Analysis ([add Kaggle link])

## 🎯 Business Problem

Zomato lists restaurants with very different prices, cuisines and customer engagement, so one-size-fits-all marketing is wasteful. This project asks: can restaurants be grouped automatically into segments that support targeted promotions, recommendations and peer benchmarking?

**Who benefits:** Zomato marketing and product teams (targeted campaigns), restaurant owners (benchmarking against peers), and diners (better recommendations).

## 🔄 Pipeline

Raw CSVs → cleaning and aggregation → feature engineering → exclude unreviewed restaurants → StandardScaler + PCA → K-Means and Hierarchical clustering → validation → MLflow tracking → Gemini analysis → Streamlit dashboard.

- **Cleaning:** removed 36 duplicate reviews, converted Cost from text to numbers, dropped the non-numeric rating "Like", and parsed dates.
- **Features:** per-restaurant average rating, review length, picture count, number of cuisines and collections, plus the top-10 cuisines one-hot encoded.
- **Preprocessing:** excluded 5 restaurants with no reviews, dropped Num_Reviews (capped at 100), standardised, and applied PCA (16 features → 11 components, 91% variance).
- **Modelling:** K-Means for k = 2 to 10, with k chosen automatically by the highest silhouette score, plus Hierarchical (Ward) for comparison.
- **Validation:** an 80/20 split with the scaler, PCA and K-Means fitted on the training split only and scored on the test split, plus a stability check across 10 random seeds.
- **Tracking:** MLflow logs every run (parameters, metrics, model, cluster profile).
- **GenAI:** Gemini describes each segment and suggests marketing strategies.
- **Dashboard:** Streamlit app to explore segments and read the Gemini analysis.

## 📊 EDA Highlights

- Cost is right-skewed: median ₹700, mean ₹861, up to ₹2,800 for two.
- North Indian (about 60 restaurants) and Chinese (about 43) dominate the cuisines.
- Ratings are polarised: about 3,800 five-star and about 1,700 one-star reviews, with few in between.
- Cost vs rating correlation is 0.41: pricier restaurants tend to rate higher, but price does not guarantee quality.
- Review length and pictures are strongly related (0.80).
- 7 of the 10 most expensive restaurants are inside hotels.
- Review volume spikes in mid-2018 and grows through 2019, likely reflecting how the data was collected.

## 🤖 Results

| Metric | Value |
|---|---|
| K-Means silhouette (k = 10) | 0.256 |
| Hierarchical (Ward) silhouette | 0.247 |
| K-Means train / test silhouette | 0.268 / 0.123 |
| Seed stability (Adjusted Rand Index) | 0.691 |

Silhouette was highest at k = 10 (0.256), with k = 2 at 0.204 and k = 6 at 0.207, and inertia fell smoothly with no sharp elbow, so silhouette decided k. K-Means and Hierarchical score similarly. A score around 0.25 means weak-to-fair separation, which is expected with overlapping cuisines and only 100 restaurants. The test score is noisy because the test set has just 20 restaurants. The segments are descriptive groupings, not hard boundaries.

### Segments discovered

| # | Segment | Size | Avg cost | Avg rating | Defining traits |
|---|---|---|---|---|---|
| 0 | Dessert & Bakery Spots | 12 | ₹508 | 3.62 | Desserts, bakery, café |
| 1 | Mid-Premium Multi-Cuisine Dining | 12 | ₹1,254 | 3.66 | North Indian, Chinese, Continental |
| 2 | Biryani & Indo-Chinese Restaurants | 13 | ₹662 | 3.39 | Biryani + North Indian + Chinese |
| 3 | Budget Fast Food (Low Rated) | 6 | ₹483 | 3.00 | Fast and street food; lowest rated |
| 4 | Premium Hotel Fine Dining | 10 | ₹1,730 | 3.90 | Italian, Continental, Asian |
| 5 | Trendy High-Engagement Hangouts | 9 | ₹778 | 3.75 | Few cuisines, most photos |
| 6 | Single-Cuisine Casual Eateries | 20 | ₹653 | 3.55 | Largest group, mostly North Indian |
| 7 | South Indian & Andhra Family | 6 | ₹633 | 3.47 | South Indian + North Indian |
| 8 | Kebab & Barbecue Grills | 6 | ₹1,017 | 3.79 | Kebab and BBQ |
| 9 | Premium Asian Dining | 6 | ₹1,217 | 3.96 | Asian, Thai, Sushi; highest rated |

**Takeaways:** premium Asian and hotel fine dining are the highest rated, while budget fast food and biryani/Indo-Chinese are the lowest. Price alone doesn't define a segment, since five segments cost about ₹500–780 and cuisine and engagement separate them. Segment names are my interpretation of each cluster's statistics.

## 🧠 GenAI Integration (Gemini)

For every segment, Gemini returns a description, the target customer, and two marketing strategies, saved to `zomato_cluster_analysis.txt`.

- **No hard-coded secrets:** the API key comes from Colab Secrets, then an environment variable, then a secure prompt.
- **Model fallback:** the notebook checks which Gemini models your key can access, retries on temporary errors, and tries the next model if one fails.
- **Grounded prompt:** Gemini sees only each segment's statistics, top cuisines and the overall averages.
- **Honest fallback:** if every model fails, a clearly labelled rule-based summary is written, never a fake AI output.
- Gemini's customer descriptions are interpretations of the statistics, not measured customer data, and its text should be checked against the numbers before use.

## 🖥️ Streamlit Dashboard

`app.py` reads the saved CSV and Gemini analysis, so it needs no API key. It offers a segment selector, cost and cuisine filters, summary metrics, a cost-vs-rating chart, a segment overview table, a restaurant list sorted by rating, and a Gemini analysis panel.

## 🧪 Experiment Tracking

MLflow (local SQLite backend) logs one run per k plus a final run with parameters, silhouette, inertia, validation metrics, the model and the cluster profile. Azure ML was not used because an Azure subscription requires a credit or debit card for verification. MLflow is the same tracking API Azure ML uses, so switching only requires changing the tracking URI.

## 📁 Repository Structure

```
.
├── zomato_clustering.ipynb          # full analysis (cleaning, EDA, clustering, MLflow, Gemini)
├── app.py                           # Streamlit dashboard
├── zomato_clusters.csv              # restaurants with cluster ids and segment names
├── zomato_cluster_analysis.txt      # Gemini segment analysis
├── requirements.txt                 # Python dependencies
└── README.md
```

## 🛠️ Setup

1. Install Python 3.10+ and run `pip install -r requirements.txt`.
2. Download the two Kaggle CSVs and place them next to the notebook. The notebook reads `Zomato Restaurant names and Metadata (1).csv` and `Zomato Restaurant reviews (1).csv`, so rename your downloads to match, or edit the paths in the notebook.
3. Open the notebook in Colab (add your key under Secrets as `GEMINI_API_KEY`) or locally with the `GEMINI_API_KEY` environment variable, and run all cells.
4. Run the dashboard:

```bash
streamlit run app.py
```

To deploy for free, push the repo to GitHub and create an app on Streamlit Community Cloud with `app.py` as the main file. Never commit your API key.

Suggested `requirements.txt`:

```
pandas
numpy
matplotlib
seaborn
scikit-learn
scipy
mlflow
google-genai
streamlit
```

## ⚠️ Limitations & Future Work

**Limitations:**
- Small single-city dataset (100 restaurants, some segments of only 6).
- Reviews are capped at about 100 per restaurant.
- Weak-to-fair cluster separation (silhouette about 0.25).
- k = 10 was chosen on the full dataset and sits at the top of the searched range (2–10), so the train/test score is only a rough check.
- Review text is unused.
- Gemini output is unvalidated.
- The dashboard shows saved results rather than calling Gemini live.

**Future work:** sentiment analysis of reviews as a clustering feature, DBSCAN comparison, more cities, live Gemini explanations in the app, and Azure ML tracking and deployment.

## 🧰 Tech Stack

Python · Pandas · NumPy · SciPy · Matplotlib · Seaborn · scikit-learn · MLflow · Google Gemini API · Streamlit

