# Question 1 (5 points)
# Load crime.csv into a pandas DataFrame. Focus on the column ViolentCrimesPerPop. Using
# Python, compute and print the following statistical measures for this column:
    # • Mean
    # • Median
    # • Standard deviation
    # • Minimum value
    # • Maximum value
# After computing these values, write comments in your code (using #) answering the following:
    # • Compare the mean and median. Does the distribution look symmetric or skewed? Explain
    # briefly.
    # • If there are extreme values (very large or very small), which statistic is more affected: mean or median?
    # Explain why.
import pandas as pd
crime_dataframe = pd.read_csv("crime1.csv")


print("Statistics on Violent Crimes per Population Data")
print(f'Mean: {crime_dataframe["ViolentCrimesPerPop"].mean()}')
print(f'Median: {crime_dataframe["ViolentCrimesPerPop"].median()}')
print(f'Standard Deviation: {crime_dataframe["ViolentCrimesPerPop"].std()}')
print(f'Minimum Value: {crime_dataframe["ViolentCrimesPerPop"].min()}')
print(f'Maximum Value: {crime_dataframe["ViolentCrimesPerPop"].max()}')

#The mean (0.4412) is higher than the median (0.39) which suggests that the data set is right skewed. This means there
# are some communities with higher crime rates pulling the mean upward while most values are on the lower end.

# If there are extreme values in the data set the mean is affected more than the median. The mean is more affected by extreme values
# because it adds up all the values, so outliers directly change the total. The median only looks at the middle value
# when data is sorted, so extreme values don't affect it as much which makes it more reliable when there are outliers.