from flask import Flask, render_template, request
import joblib, os, json, pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

app = Flask(__name__)
MODEL_PATH = 'models/agg_model.pkl'
SCALER_PATH = 'models/scaler.pkl'
DESC_PATH = 'models/cluster_descriptions.json'
DATA_PATH = 'data/customers.csv'

model = None
scaler = None
descriptions = {}

def load_resources():
    global model, scaler, descriptions
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
    if os.path.exists(SCALER_PATH):
        scaler = joblib.load(SCALER_PATH)
    if os.path.exists(DESC_PATH):
        with open(DESC_PATH,'r') as f:
            descriptions = json.load(f)

@app.route('/', methods=['GET','POST'])
def index():
    if request.method == 'POST':
        try:
            paint = float(request.form.get('paint_spend', 0))
            sketch = float(request.form.get('sketch_spend', 0))
            craft = float(request.form.get('craft_spend', 0))
            books = float(request.form.get('books_spend', 0))
            pottery = float(request.form.get('pottery_spend', 0))
        except ValueError:
            return 'Invalid input', 400

        X = np.array([[paint, sketch, craft, books, pottery]])
        if scaler is None or model is None:
            return 'Model not found. Run train.py first.', 500
        Xs = scaler.transform(X)
        # For AgglomerativeClustering we don't have predict; but since model fitted on scaled data,
        # we can assign label by nearest cluster mean (in scaled space)
        import numpy as _np
        cluster_means = _np.loadtxt('models/cluster_means.csv', delimiter=',', skiprows=1, usecols=range(1,6))
        # scale cluster means too using scaler? cluster_means are in original scale, so scale them
        cluster_means_scaled = scaler.transform(cluster_means)
        dists = _np.linalg.norm(cluster_means_scaled - Xs, axis=1)
        label = int(_np.argmin(dists))

        # create radar plot for the user's profile
        cats = ['paint_spend','sketch_spend','craft_spend','books_spend','pottery_spend']
        values = [paint, sketch, craft, books, pottery]
        angles = np.linspace(0, 2*np.pi, len(cats), endpoint=False).tolist()
        angles += angles[:1]
        vals = values + values[:1]
        fig = plt.figure(figsize=(4,4))
        ax = fig.add_subplot(111, polar=True)
        ax.plot(angles, vals, linewidth=2, color='#4c78a8')
        ax.fill(angles, vals, alpha=0.25, color='#4c78a8')
        ax.set_thetagrids(np.degrees(angles[:-1]), cats)
        ax.set_title('Your spending profile', y=1.08)
        plt.tight_layout()
        os.makedirs('static/plots', exist_ok=True)
        user_plot = f'static/plots/user_profile.png'
        fig.savefig(user_plot, dpi=120)
        plt.close(fig)

        desc = descriptions.get(str(label), {})
        return render_template('result.html', cluster=label, desc=desc, user_plot=user_plot)
    else:
        return render_template('index.html')

if __name__ == '__main__':
    load_resources()
    app.run(host='0.0.0.0', port=5200, debug=True)
