# Question 4 (10 points)
# Using the training and testing data from Question 3, train a K-Nearest Neighbors classifier. Set
# the number of neighbors to k = 5. Train the model using the training data. Then use the trained
# model to predict the labels of the test data.
# After making predictions:
# • Compute and display the confusion matrix
# • Compute and print Accuracy
# • Compute and print Precision
# • Compute and print Recall
# • Compute and print F1-score
# Then write comments in your code (5–7 sentences) explaining:
# • What True Positive, True Negative, False Positive, and False Negative mean in the context
# of kidney disease prediction
# • Why accuracy alone may not be enough to evaluate a classification model
# • Which metric is most important if missing a kidney disease case is very serious, and why

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score


kidney_disease_dataframe = pd.read_csv("kidney_disease.csv")

# Replace ? with NaN so knn will work
kidney_disease_dataframe = kidney_disease_dataframe.replace("?", np.nan)

# original_rows = len(kidney_disease_dataframe)# check row count before drop

# Drop rows with missing values
kidney_disease_dataframe = kidney_disease_dataframe.dropna()
#
# new_rows = len(kidney_disease_dataframe) # check row count after drop

# print(f"Original rows: {original_rows}")
# print(f"Rows after drop(): {new_rows}")
# print(f"Rows removed: {original_rows - new_rows}")

y = kidney_disease_dataframe['classification']
X = kidney_disease_dataframe.drop(columns=['classification'])

# Convert categorical variables to numeric
X = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.3, random_state=2)

knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train, y_train)

predictions = knn_model.predict(X_test)

print("Confusion Matrix")
print(confusion_matrix(y_test, predictions))

print(f"Accuracy: {accuracy_score(y_test, predictions)}")
print(f"Precision: {precision_score(y_test, predictions, pos_label='ckd')}")
print(f"Recall: {recall_score(y_test, predictions, pos_label='ckd')}")
print(f"F1 Score: {f1_score(y_test, predictions, pos_label='ckd')}")

#242/400 rows were dropped due to missing values in the data set. I chosed to keep these rows removed instead of estimating
# or altering the data set in any way since I would end up altering around 60% of rows. This would create unreliable
# artificial data


# In this example, a True Positive means the model predicts chronic kidney disease(‘ckd’) and the patient actually has
# kidney disease.

# A True Negative means the model predicts not chronic kidney disease (‘notckd’) and the patient truly does not have
# kidney disease.

# A False Positive means the model predicts ckd when the patient does not have it.

# A False Negative means the model predicts notckd when the patient actually has kidney disease.
# Accuracy alone is not enough because it measures overall correctness (True Positive + True Negative) but does not show
# how well the model detects true ckd cases. A model can have high accuracy , but low recall if it misses many true ckd
# patients, especially when one class is more common.

# If missing a kidney disease case is very serious, then recall is the most important metric because it measures how
# many real ckd cases the model correctly identifies and minimizes false negatives. False negatives are dangerous since
# it tells a patient they are healthy when they truly have ckd. The patient would then not immediately seek treatment,
# if they ever do.
