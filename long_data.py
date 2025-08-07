import pandas as pd
import matplotlib.pyplot as pt
import sklearn.linear_model as lm

mydata = pd.read_csv("long_data.csv")
x = mydata[["no_of_hours"]]
y = mydata[["score"]]

pt.scatter(x,y)
pt.show()
model=lm.LinearRegression()
model.fit(x,y)
print(model.predict([[8]]))

model =lm.LinearRegression()
