import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score

# X = data
# Y = labels 


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2
)

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42)

rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)

cm=confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

precision_weighted = precision_score(y_test, y_pred, average="weighted")
recall_weighted = recall_score(y_test, y_pred, average="weighted")

print(f"Weighted Precision: {precision_weighted}")
print(f"Weighted Recall: {recall_weighted}")

