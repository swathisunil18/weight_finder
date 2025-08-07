import pandas as pd
import matplotlib.pyplot as pt
import sklearn.linear_model as lm

mydata=pd.read_csv("bus.csv")
print(mydata)

x= mydata[["km"]]
y= mydata[["buscharge"]]
pt.scatter(x,y)
pt.show()
model = lm.LinearRegression()
model.fit(x,y)
print(model.predict([[55]]))