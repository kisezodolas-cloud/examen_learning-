import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.impute import SimpleImputer
# Importation des 4 modèles
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

# 1. Charger les données
data = pd.read_csv('data/train.csv')
features = ['LotArea', 'YearBuilt', '1stFlrSF', '2ndFlrSF', 'FullBath', 'BedroomAbvGr', 'TotRmsAbvGrd']
X = data[features]
y = data['SalePrice']

# 2. Séparation pour tester la performance
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Imputation (Appliquée sur l'ensemble)
imputer = SimpleImputer(strategy='median')
X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

# 4. Liste des 4 modèles à comparer
models = {
    "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
    "GradientBoosting": GradientBoostingRegressor(random_state=42),
    "LinearRegression": LinearRegression(),
    "DecisionTree": DecisionTreeRegressor(random_state=42)
}

best_model = None
best_score = float('inf') # Initialiser avec l'infini pour trouver le minimum
best_name = ""

# 5. Boucle d'entraînement et sélection du meilleur
for name, model in models.items():
    model.fit(X_train_imputed, y_train)
    predictions = model.predict(X_test_imputed)
    score = mean_absolute_error(y_test, predictions)
    
    print(f"{name} - Erreur moyenne (MAE) : {score:.2f}")
    
    if score < best_score:
        best_score = score
        best_model = model
        best_name = name

print(f"\nLe meilleur modèle est : {best_name} avec une erreur de {best_score:.2f}")

# 6. Sauvegarde du gagnant
if not os.path.exists('models'):
    os.makedirs('models')

joblib.dump(best_model, 'models/model.pkl')
joblib.dump(imputer, 'models/imputer.pkl')

print("Modèle gagnant sauvegardé avec succès dans 'models/' !")