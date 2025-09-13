# simple-linear-regresssion-new
import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression

from sklearn.metrics import mean_squared_error, r2_score

data = {

    "Hours_Studied": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    
    "Marks_Scored":  [35, 40, 50, 55, 60, 65, 70, 80, 85, 95]
}

df = pd.DataFrame(data)

# Display dataset

print("Dataset:\n", df.head())

df

<img width="364" height="576" alt="image" src="https://github.com/user-attachments/assets/ad5bbaa9-c8c8-4f28-9d79-d7456aa42f62" />

X = df[["Hours_Studied"]]   # Independent variable

y = df["Marks_Scored"]      # Dependent variable

# Step 4: Train-test split
X_train, X_test, y_train, y_test = train_test_split(

    X, y, test_size=0.2, random_state=42
    
)
model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nModel Parameters:")

print("Intercept (b0):", model.intercept_)

print("Slope (b1):", model.coef_[0])

print("\nEvaluation Metrics:")

print("Mean Squared Error:", mean_squared_error(y_test, y_pred))

print("R² Score:", r2_score(y_test, y_pred))

   <img width="384" height="165" alt="image" src="https://github.com/user-attachments/assets/d378114a-0a18-47e5-9728-b1d27864648f" />

plt.figure(figsize=(8,6))

plt.scatter(X, y, color='blue', label="Actual Data")

plt.plot(X, model.predict(X), color='red', linewidth=2, label="Regression Line")

plt.xlabel("Hours Studied")

plt.ylabel("Marks Scored")

plt.title("Simple Linear Regression: Predicting Marks")

plt.legend()

plt.grid(True)

plt.show()



<img width="914" height="686" alt="image" src="https://github.com/user-attachments/assets/efe66479-7a91-4c44-aff8-29ffdb5cf7e4" />

hours = 7.5

predicted_marks = model.predict([[hours]])

print(f"\nPredicted marks for {hours} hours of study = {predicted_marks[0]:.2f}")


<img width="438" height="26" alt="image" src="https://github.com/user-attachments/assets/f58c4583-dac8-4411-aac0-53e2276ffa7f" />



  

