# Question 5 (5 points)
# Using the same training and testing data, train multiple KNN models using different values of k.
# Train models for:
# k = 1, 3, 5, 7, 9
# For each value of k, compute the test accuracy and store the results. Create a small table
# showing each value of k and its corresponding accuracy.
# Identify which value of k gives the highest test accuracy.
# Finally, write comments in your code (3–5 sentences) explaining:
    # • How changing k affects the behavior of the model
    # • Why very small values of k may cause overfitting
    # • Why very large values of k may cause underfitting

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score


kidney_disease_dataframe = pd.read_csv("kidney_disease.csv")

# Replace ? with NaN so knn will work
kidney_disease_dataframe = kidney_disease_dataframe.replace("?", np.nan)

# Drop rows with missing values
kidney_disease_dataframe = kidney_disease_dataframe.dropna()

y = kidney_disease_dataframe['classification']
X = kidney_disease_dataframe.drop(columns=['classification'])

# Convert categorical variables to numeric
X = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.3, random_state=2)

#Q5 values of k to test
k_values_q5 = [1, 3, 5, 7, 9]

results = []

for k in k_values_q5:
    knn_model = KNeighborsClassifier(n_neighbors=k)
    knn_model.fit(X_train, y_train)
    predictions = knn_model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    results.append({"k": k, "accuracy": accuracy})

results_dataframe = pd.DataFrame(results)

print("Test Accuracy for Different Values of k")
print(results_dataframe)


highest_accuracy_kvalue = results_dataframe.loc[results_dataframe["accuracy"].idxmax()]

print(f"Highest Accuracy: k = {highest_accuracy_kvalue['k']} with accuracy = {highest_accuracy_kvalue['accuracy']}")

#242/400 rows were dropped due to missing values in the data set. I chosed to keep these rows removed instead of estimating
# or altering the data set in any way since I would end up altering around 60% of rows. This would create unreliable
# artificial data

# Changing k changes how many neighbors the model considers when making a prediction. When k is small the model focuses
# on just a few nearby data points, making it more sensitive to local patterns and individual data points. When k is large
# the model averages over many neighbors, which smooths out the predictions and makes the model consider broader trends in
# the data instead of specific details.

# Very small values of k can cause overfitting because the model only looks at the single closest neighbor to
# make predictions. This means the model basically memorizes the training data and becomes too sensitive to noise or
# random variations in individual data points. If there's an outlier or a weird data point in the training set, a small k '
# 'will be heavily influenced by it and won't generalize well to new data

# Very large values of k can cause underfitting because the model averages over too many neighbors which oversimplifies
# the predictions from the model. When k is too big the model might include neighbors that are actually quite different from
# the point being predicted and smooth over patterns and details in the data. This makes the model too general and it misses
# important details that would help it make accurate predictions on both training and test data.
