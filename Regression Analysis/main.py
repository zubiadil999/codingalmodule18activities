import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1. Data Taiyar Karna (Years of Experience vs Salary)
# X = Experience (Independent Variable), y = Salary (Dependent Variable)
X = np.array([[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]])
y = np.array([30000, 35000, 42000, 50000, 58000, 65000, 72000, 81000, 89000, 98000])

# 2. Model Create aur Train karna
model = LinearRegression()
model.fit(X, y)

# 3. Prediction Karna
# Maan lo humein 5.5 years experience wale ki salary pata karni hai
experience = 5.5
predicted_salary = model.predict([[experience]])

print(
    f"Predicted Salary for {experience} years of experience: ₹{predicted_salary[0]:.2f}"
)

# 4. Regression Line ko Visualize karna
plt.scatter(X, y, color="blue", label="Actual Data")  # Original points
plt.plot(X, model.predict(X), color="red", label="Regression Line")  # Best fit line
plt.title("Experience vs Salary (Regression Analysis)")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.legend()
plt.show()
