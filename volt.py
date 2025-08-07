import pandas as pd
import matplotlib.pyplot as pt
import sklearn.linear_model as lm

mydata = pd.read_csv("volt.csv")
x = mydata[["volt"]]
y = mydata[["current"]]

pt.scatter(x,y)
pt.show()
model=lm.LinearRegression()
model.fit(x,y)
print(model.predict([[7]]))

model =lm.LinearRegression()
