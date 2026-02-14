#Using the same dataset (crime.csv) and the column ViolentCrimesPerPop, create two plots using
# matplotlib: First, create a histogram that shows how the values are distributed. Second, create
# a box plot for the same data.
# Each plot must include:
# • A clear title
# • X-axis label
# • Y-axis label
# After generating the plots, write comments in your code describing:
# • What the histogram shows about how the data values are spread
# • What the box plot shows about the median
# • Whether the box plot suggests the presence of outliers
# Your explanations should be 5–7 sentences total, written as comments.


import matplotlib.pyplot as plt
import pandas as pd

crime_dataframe = pd.read_csv("crime1.csv")

violent_crimes_per_pop_column = crime_dataframe["ViolentCrimesPerPop"]

plt.hist(violent_crimes_per_pop_column, bins=20, color='blueviolet', edgecolor="indigo")
plt.title("Historgram of Violent Crimes per Population")
plt.xlabel("Violent Crimes per Population")
plt.ylabel("Frequency")

plt.show()

plt.boxplot(violent_crimes_per_pop_column,
    patch_artist =True,
    boxprops = dict(facecolor='paleturquoise', edgecolor='black'),
    medianprops = dict(color='darkorange'),
    whiskerprops = dict(color='black'),
    capprops = dict(color='black'))

plt.title("Distribution of Violent Crime Rates")
plt.xlabel("Violent Crime Data")
plt.ylabel("Violent Crime per Population")

plt.show()

# The histogram shows that most communities have violent crime rates clustered between 0.1 and 0.4, with the highest bar
# around 0.2. The data is spread out across the whole range from 0 to 1, but there are more cities on the lower end than
# the higher end and a spike around 1.0 on the right edge of the histogram.
#
# The box plot shows the median is around 0.4. This is the true midpoint of the data meaning half the communities have
# crime rates below 0.4 and half are above it.
#
# The box plot doesn't show any outliers since the whiskers go from the bottom to the top without any dots outside.
