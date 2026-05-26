from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Charger le modèle et l'imputer
model = joblib.load('models/model.pkl')
imputer = joblib.load('models/imputer.pkl')

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        # Récupérer les données du formulaire (exemple pour 7 caractéristiques)
        features = [float(x) for x in request.form.values()]
        features_array = np.array(features).reshape(1, -1)
        
        # Prétraitement et prédiction
        features_imputed = imputer.transform(features_array)
        prediction = model.predict(features_imputed)[0]
        
    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)