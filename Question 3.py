# Question 3 (5 points)
# Load kidney disease.csv into a pandas DataFrame. Create a feature matrix X that contains all
# columns except classification. Create a label vector y using the classification column.
# Then split the dataset into:
# • Training data (70%)
# • Testing data (30%)
# Use train test split with a fixed random state.
# After performing the split, write comments in your code explaining:
# • Why we should not train and test a model on the same data
# • What the purpose of the testing set is

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

kidney_disease_dataframe = pd.read_csv('kidney_disease.csv')

y = kidney_disease_dataframe['classification']
X = kidney_disease_dataframe.drop(columns=['classification'])
print(X.shape)

print(X.shape[1])

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.3, random_state=1)

model = LogisticRegression(max_iter = 1000)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

#We should not train and test on the same data because the model will just memorize the training examples instead of
# learning general patterns. If we test on data the model has already seen, it will perform artificially well during
# testing but fail when it encounters new, real-world data it hasn't seen before. This gives us a false sense of how
# good the model actually is.

# The purpose of the testing set is to evaluate how well the model performs on a completely new data set it has never seen
# during training. This gives us a accurate estimate of how the model will perform in the real world when making predictions
# on future patients.
