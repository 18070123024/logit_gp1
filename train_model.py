import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# =========================
# Load dataset
# =========================
data = pd.read_csv("data/project10_retail banking customers.csv")

# Drop ID
data.drop("Customer_ID", axis=1, inplace=True)

# =========================
# Encoding (as per notebook)
# =========================
education_mapping = {
    'Post-Graduate': 0,
    'Graduate': 1,
    'Undergraduate': 2
}
data['Education'] = data['Education'].map(education_mapping)

gender_mapping = {'Male': 0, 'Female': 1}
data['Gender'] = data['Gender'].map(gender_mapping)

occupation_mapping = {val: i for i, val in enumerate(data['Occupation'].unique())}
data['Occupation'] = data['Occupation'].map(occupation_mapping)

# =========================
# Final selected features
# =========================
features = [
    'Gender',
    'Education',
    'Occupation',
    'Avg_Monthly_Balance',
    'Savings_Account',
    'Credit_Card',
    'Home_Loan',
    'Personal_Loan',
    'Insurance',
    'Mutual_Fund',
    'FD'
]

X = data[features]
y = data['Cross_Sell_Accepted']

# =========================
# Train-test split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =========================
# Train model
# =========================
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# =========================
# Save artifacts
# =========================
joblib.dump(model, "model.pkl")
joblib.dump(features, "features.pkl")
joblib.dump(education_mapping, "education_mapping.pkl")
joblib.dump(occupation_mapping, "occupation_mapping.pkl")

print("✅ Model and supporting files saved successfully")
