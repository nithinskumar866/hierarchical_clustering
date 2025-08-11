import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib, os, json

os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('static/plots', exist_ok=True)

np.random.seed(42)
N = 500

paint = np.random.gamma(2.5, 80, N) + np.random.normal(0,20,N)
sketch = np.random.gamma(2.0, 60, N) + np.random.normal(0,15,N)
craft = np.random.gamma(1.8, 70, N) + np.random.normal(0,18,N)
books = np.random.gamma(1.2, 40, N) + np.random.normal(0,10,N)
pottery = np.random.gamma(1.0, 50, N) + np.random.normal(0,12,N)

for i in range(N):
    if np.random.rand() < 0.15:
        paint[i] *= 3
        sketch[i] *= 1.5
    if np.random.rand() < 0.12:
        craft[i] *= 3.5
        pottery[i] *= 1.2
    if np.random.rand() < 0.08:
        books[i] *= 4
    if np.random.rand() < 0.06:
        pottery[i] *= 4.5

df = pd.DataFrame({
    'paint_spend': np.clip(np.round(paint,2), 0, None),
    'sketch_spend': np.clip(np.round(sketch,2), 0, None),
    'craft_spend': np.clip(np.round(craft,2), 0, None),
    'books_spend': np.clip(np.round(books,2), 0, None),
    'pottery_spend': np.clip(np.round(pottery,2), 0, None),
})

df.to_csv('data/customers.csv', index=False)

scaler = StandardScaler()
X = scaler.fit_transform(df.values)

n_clusters = 5
model = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
labels = model.fit_predict(X)
df['cluster'] = labels

cluster_means = df.groupby('cluster').mean().reset_index()

joblib.dump(model, 'models/agg_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
cluster_means.to_csv('models/cluster_means.csv', index=False)
df.sample(10, random_state=1).to_csv('models/sample_customers.csv', index=False)

Z = linkage(X, method='ward')
plt.figure(figsize=(10, 4))
dendrogram(Z, no_labels=True, color_threshold=0.0, truncate_mode='lastp', p=60)
plt.title('Dendrogram (truncated)')
plt.tight_layout()
plt.savefig('static/plots/dendrogram.png', dpi=150)
plt.close()

categories = ['paint_spend','sketch_spend','craft_spend','books_spend','pottery_spend']
angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
angles += angles[:1]

for i,row in cluster_means.iterrows():
    values = row[categories].tolist()
    values += values[:1]
    fig = plt.figure(figsize=(4,4))
    ax = fig.add_subplot(111, polar=True)
    ax.plot(angles, values, linewidth=2)
    ax.fill(angles, values, alpha=0.25)
    ax.set_thetagrids(np.degrees(angles[:-1]), categories)
    ax.set_title(f'Cluster {int(row["cluster"])} profile', y=1.08)
    ax.set_ylim(0, df[categories].values.max()*1.1)
    plt.tight_layout()
    fig.savefig(f'static/plots/cluster_{int(row["cluster"])}_radar.png', dpi=120)
    plt.close(fig)

descriptions = {}
for i,row in cluster_means.iterrows():
    vals = row[categories].values
    dominant = categories[int(np.argmax(vals))]
    descriptions[int(row['cluster'])] = {
        'dominant': dominant,
        'avg_paint': float(row['paint_spend']),
        'avg_sketch': float(row['sketch_spend']),
        'avg_craft': float(row['craft_spend']),
        'avg_books': float(row['books_spend']),
        'avg_pottery': float(row['pottery_spend']),
        'note': f'Typical customers in this segment spend most on {dominant.replace("_"," ")}.'
    }

with open('models/cluster_descriptions.json','w') as f:
    json.dump(descriptions, f, indent=2)

print('Done')
