import pandas as pd
import matplotlib.pyplot as pt
import sklearn.linear_model as lm

mydata=pd.read_csv("gold.csv")
print(mydata)

x= mydata[["gram"]]
y= mydata[["goldrate"]]
pt.scatter(x,y)
pt.show()
model = lm.LinearRegression()
model.fit(x,y)
print(model.predict([[5]]))