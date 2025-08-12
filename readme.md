# Agglomerative Clustering-Based Customer Segmenter

> A **web-based Customer Segmentation System** built using the **Agglomerative Clustering** algorithm and deployed with Flask.
> Categorize customers into segments based on their spending habits on items like **paint**, **sketch**, **craft**, **books**, and **pottery**.

-----

## Overview

This project uses an **Agglomerative Clustering machine learning model** to group customers into spending segments.
The **Flask web app** allows users to:

  - Enter their spending habits
  - Get an instant customer segment classification
  - View a custom spending profile and a description of their cluster on a web page

-----

## Project Structure

```
customer-segmenter/
│
├── app.py # Flask web application
├── train.py # Script to train the clustering model, generate plots, and create cluster descriptions
├── data/
│ └── customers.csv # Dataset used to train the model
├── models/
│ ├── agg_model.pkl # Serialized Agglomerative Clustering model
│ ├── cluster_means.csv # CSV containing the mean spending for each cluster
│ ├── cluster_descriptions.json # JSON with descriptions for each cluster
│ └── scaler.pkl # Serialized scaler for preprocessing
│
├── static/
│ ├── plots/
│ │ ├── dendrogram.png # Visualization of the clustering process
│ │ ├── cluster_0_radar.png # Radar plot for a specific cluster
│ │ └── ...
│ └── styles.css # CSS for styling the web pages
│
└── templates/
  ├── index.html # Input form UI
  └── result.html # Result page UI
```

-----

## How It Works

### 1 Model Training (`train.py`)

  - Generates a synthetic dataset of customer spending and saves it to `customers.csv`.
  - Scales the features (spending categories) using `StandardScaler`.
  - Trains an **AgglomerativeClustering** model with 5 clusters using the `ward` linkage method.
  - Creates and saves a dendrogram plot, radar plots for each cluster, and a JSON file with cluster descriptions.
  - Saves the trained model and scaler for later use.

### 2 Web Application (`app.py`)

  - Loads the pre-trained model, scaler, and cluster descriptions.
  - Accepts **user spending inputs** from the form.
  - Scales the user's input data using the saved `StandardScaler`.
  - Determines the user's cluster by finding the nearest cluster mean in the scaled space.
  - Generates a radar plot to visualize the user's spending profile.
  - Displays the assigned cluster and its description on an HTML page.

-----

## Example Visuals

### Web App Input Form
![alt text](image-2.png)

-----

### Prediction Result Page
![alt text](image-3.png)
-----

## Installation & Setup

```bash
# Clone the repository
git clone https://github.com/nithinskumar866/hierarchical_clustering.git
cd customer-segmenter

# Install dependencies
pip install -r requirements.txt

# Train the model and generate plots
python train.py

# Run the web application
python app.py
```

Visit **[http://127.0.0.1:5200/](https://www.google.com/search?q=http://127.0.0.1:5200/)** in your browser.

-----

## Sample Dataset

Example rows from `data/customers.csv`:

```
paint_spend,sketch_spend,craft_spend,books_spend,pottery_spend
222.68,81.31,92.55,54.14,9.74
175.24,207.98,344.04,37.21,152.29
128.18,98.41,84.39,0.0,57.49
...
```

-----

## Features

  - Predict customer segments using **Agglomerative Clustering**.
  - Accepts spending on **Paint, Sketch, Craft, Books, and Pottery**.
  - Simple Flask-based web interface.
  - Visualizes user spending with a radar plot.
  - Provides descriptions for each customer segment.

-----

## Future Enhancements

  - Integrate with a real customer database.
  - Use a different clustering algorithm (e.g., K-Means) for comparison.
  - Allow users to see the cluster profiles of all segments.
  - Add authentication for a secure application.
  - Improve the UI with a more modern front-end framework.