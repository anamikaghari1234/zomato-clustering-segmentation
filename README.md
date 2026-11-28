# 🍽️ Zomato Restaurant Segmentation (Clustering + GenAI)

Groups 100 Hyderabad restaurants into 10 business-meaningful segments using **K-Means** and **Hierarchical clustering**, tracks experiments with **MLflow**, uses the **Gemini API** to describe each segment and suggest marketing strategies, and presents everything in a **Streamlit** dashboard.

**Type:** Clustering (Unsupervised) · **Live app:** [[Streamlit link]](https://zomato-clustering-segmentation-n5ztybxeqf8uot8mcrgubc.streamlit.app/) · **Video:** [link] · **Report:** (https://docs.google.com/document/d/1NZ-kvB2otC3Ypol4sb-JFpoeA8TSZuiOG1bR0h9PsF8/edit?usp=sharing)

## Problem
Restaurants on Zomato differ widely in price, cuisine and customer engagement. Segmenting them supports targeted promotions, better recommendations and peer benchmarking for restaurant owners.

## Data
Kaggle - *Zomato Restaurant Clustering and Sentiment Analysis* (place the CSVs in `data/`)
- `zomato_metadata.csv`: 105 restaurants (cost, cuisines, collections, timings)
- `zomato_reviews.csv`: 10,000 reviews (rating, text, pictures, time)

## Approach
1. **Cleaning:** removed 36 duplicate reviews, parsed cost/ratings/dates, handled missing values
2. **Features:** per-restaurant average rating, review length, pictures, number of cuisines/collections, top-10 cuisine one-hot
3. **EDA:** 7 visualisations (cost,
