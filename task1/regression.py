import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

random_gen = np.random.default_rng(42)

num_students = 300
study_hours = random_gen.uniform(0.5, 10, num_students).round(1)
attendance = random_gen.uniform(60, 100, num_students).round(1)
marks = 35 + 5.2 * study_hours + 0.1 * attendance + random_gen.normal(0, 4, num_students)

raw_data = pd.DataFrame({
    "student_id": range(1, num_students + 1),
    "study_hours": study_hours,
    "attendance_pct": attendance,
    "final_marks": marks.round(1),
})

raw_data.loc[random_gen.choice(num_students, 12, replace=False), "study_hours"] = np.nan
raw_data.loc[random_gen.choice(num_students, 8, replace=False), "final_marks"] = np.nan
raw_data.loc[5, "study_hours"] = 85.0
raw_data.loc[17, "final_marks"] = 240.0
raw_data = pd.concat([raw_data, raw_data.sample(6, random_state=1)], ignore_index=True)

raw_data.to_csv("student_marks_raw.csv", index=False)
students = pd.read_csv("student_marks_raw.csv")

print("RAW DATA")
print("Shape:", students.shape)
print(students.head())
print("Missing values:\n", students.isna().sum())
print("Duplicate rows:", students.duplicated().sum())

students = students.drop_duplicates()
students = students.dropna(subset=["final_marks"])
students["study_hours"] = students["study_hours"].fillna(students["study_hours"].median())
students = students[(students["final_marks"].between(0, 100)) & (students["study_hours"].between(0, 24))]
students = students.reset_index(drop=True)
print("\nCLEAN SHAPE:", students.shape)
students.to_csv("student_marks_clean.csv", index=False)

print("\n", students.describe().round(2))
print("\nCorrelation with final_marks:")
print(students.corr()["final_marks"].drop("final_marks").round(3))

plt.hist(students["final_marks"], bins=20, color="steelblue", edgecolor="white")
plt.title("Distribution of final marks")
plt.xlabel("Marks")
plt.show()

plt.scatter(students["study_hours"], students["final_marks"], alpha=0.6)
plt.title("Study hours vs final marks")
plt.xlabel("Study hours")
plt.ylabel("Marks")
plt.show()

features = students[["study_hours"]].values
target = students["final_marks"].values

shuffled = random_gen.permutation(len(features))
cut = int(0.8 * len(features))
train_idx, test_idx = shuffled[:cut], shuffled[cut:]
x_train, x_test = features[train_idx], features[test_idx]
y_train, y_test = target[train_idx], target[test_idx]

mean_h, std_h = x_train.mean(), x_train.std()
x_train_scaled = ((x_train - mean_h) / std_h).ravel()

weight, bias, learning_rate = 0.0, 0.0, 0.1
cost_log = []
for step in range(500):
    predictions = weight * x_train_scaled + bias
    errors = predictions - y_train
    weight -= learning_rate * (errors * x_train_scaled).mean()
    bias -= learning_rate * errors.mean()
    cost_log.append((errors ** 2).mean() / 2)

my_slope = weight / std_h
my_intercept = bias - weight * mean_h / std_h

my_preds = my_slope * x_test.ravel() + my_intercept
my_rmse = np.sqrt(np.mean((y_test - my_preds) ** 2))
my_r2 = 1 - np.sum((y_test - my_preds) ** 2) / np.sum((y_test - y_test.mean()) ** 2)

print("\nGRADIENT DESCENT (MY MODEL)")
print("Slope:", round(my_slope, 4), "| Intercept:", round(my_intercept, 4))
print("Test RMSE:", round(my_rmse, 3), "| R2:", round(my_r2, 4))

plt.plot(cost_log)
plt.title("Cost during gradient descent")
plt.xlabel("Iteration")
plt.ylabel("Cost")
plt.show()

sk_model = LinearRegression().fit(x_train, y_train)
sk_preds = sk_model.predict(x_test)
sk_rmse = np.sqrt(np.mean((y_test - sk_preds) ** 2))
sk_r2 = 1 - np.sum((y_test - sk_preds) ** 2) / np.sum((y_test - y_test.mean()) ** 2)

print("\nSCIKIT-LEARN MODEL")
print("Slope:", round(sk_model.coef_[0], 4), "| Intercept:", round(sk_model.intercept_, 4))
print("Test RMSE:", round(sk_rmse, 3), "| R2:", round(sk_r2, 4))

line_x = np.linspace(features.min(), features.max(), 100)
plt.scatter(x_train, y_train, alpha=0.4, label="Train")
plt.scatter(x_test, y_test, alpha=0.8, color="orange", label="Test")
plt.plot(line_x, my_slope * line_x + my_intercept, "r-", lw=3, label="My gradient descent")
plt.plot(line_x, sk_model.predict(line_x.reshape(-1, 1)), "k--", label="scikit-learn")
plt.xlabel("Study hours")
plt.ylabel("Final marks")
plt.title("My model vs scikit-learn")
plt.legend()
plt.show()