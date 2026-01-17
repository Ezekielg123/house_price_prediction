import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

df=pd.read_csv("house_data.csv")

print(df)

X=df[["Size","Bedrooms"]]
Y=df["Price"]
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)

model=LinearRegression()

model.fit(X_train,Y_train)

Y_pred=model.predict(X_test)

rmse=np.sqrt(mean_squared_error(Y_test,Y_pred))
print("RMSE:",rmse)

new_house=[[1600,3]]
predicted_price=model.predict(new_house)
print(predicted_price[0])

plt.scatter(df["Size"],df["Price"])
plt.xlabel("Size")
plt.ylabel("Price")
plt.title("House price vs size")
plt.show()
