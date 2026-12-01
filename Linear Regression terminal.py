import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

df = pd.read_csv("sample.csv")
print(df)


def Linear_Regression():
    X = df[['SAT']]
    Y = df[['GPA']]

    

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
    X_mean = X['SAT'].mean()
    Y_mean = Y['GPA'].mean()

    numearator = ((X_train['SAT'] - X_mean) * (Y_train['GPA'] - Y_mean)).sum()
    denominator = ((X_train['SAT'] - X_mean) ** 2).sum()
    slope = numearator / denominator
    intercept = Y_mean - (slope * X_mean)

    print("X mean: ", X_mean)
    print("Y mean: ", Y_mean)
    print("Slope value:", slope)
    print("Intercept value:", intercept)
    print(f"Equation: y = {intercept:.4f} + {slope:.4f}x")

    Y_pred = intercept + (slope * X_test['SAT'])
    print("Actual GPA: ")
    print(Y_test)
    print("Predicted GPA: ")
    print(Y_pred)

    mse = ((Y_test['GPA']-Y_pred)**2).sum()
    print("MSE: ", mse)

    ss_res = ((Y_test['GPA'] - Y_pred) ** 2).sum()
    ss_tot = ((Y_test['GPA'] - Y_test['GPA'].mean()) ** 2).sum()
    r_squared = 1 - (ss_res / ss_tot)
    print("R-squared: ", r_squared)

    plt.scatter(X_test['SAT'], Y_test['GPA'], color = 'blue', label = 'Actual')
    sorted_indices = np.argsort(X_test['SAT'].values)
    X_sorted = X_test['SAT'].iloc[sorted_indices]
    Y_sorted = Y_pred.iloc[sorted_indices]
    plt.plot(X_sorted, Y_sorted, color = 'red', linewidth = 2, label = 'Regression Line')
    plt.xlabel('SAT')
    plt.ylabel('GPA')
    plt.title('Linear Regression Prediction')
    plt.legend()
    plt.show()


def Quadratic_Regression():

    df = pd.read_csv("sample.csv")
    X = df['SAT']
    Y = df['GPA']

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

    n = len(X_train)

    sum_x = X_train.sum()
    sum_x2 = (X_train ** 2).sum()
    sum_x3 = (X_train ** 3).sum()
    sum_x4 = (X_train ** 4).sum()

    sum_y = Y_train.sum()
    sum_xy = (X_train * Y_train).sum()
    sum_x2y = ((X_train ** 2) * Y_train).sum()

    A = np.array([
        [n, sum_x, sum_x2],
        [sum_x, sum_x2, sum_x3],
        [sum_x2, sum_x3, sum_x4]
    ])

    B = np.array([sum_y, sum_xy, sum_x2y])

    a, b, c = np.linalg.solve(A, B)

    print("Quadratic Regression")
    print("a:", a)
    print("b:", b)
    print("c:", c)

    print(f"Equation: y = {a:.6f} + {b:.6f}x + {c:.10f}x²")

    Y_pred = a + (b * X_test) + (c * (X_test ** 2))

    mse = ((Y_test - Y_pred) ** 2).mean()

    ss_res = ((Y_test - Y_pred) ** 2).sum()
    ss_tot = ((Y_test - Y_test.mean()) ** 2).sum()

    r_squared = 1 - (ss_res / ss_tot)

    print("Mean Squared Error:", mse)
    print("R-squared:", r_squared)

    sorted_indices = np.argsort(X_test.values)

    X_sorted = X_test.iloc[sorted_indices]
    Y_sorted = Y_pred.iloc[sorted_indices]


    plt.scatter(X_test, Y_test, color='blue',label='Actual')
    plt.plot(X_sorted, Y_sorted, color='red', linewidth=2, label='Quadratic Prediction')
    plt.xlabel("SAT")
    plt.ylabel("GPA")
    plt.title("Quadratic Regression Prediction")
    plt.legend()
    plt.grid(True)
    plt.show()


def Exponential_Regression():

    df = pd.read_csv("sample.csv")

    X = df['SAT']
    Y = df['GPA']

    if (Y <= 0).any():
        print("Exponential regression requires positive GPA values.")
        return

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

    Y_log = np.log(Y_train)

    X_mean = X_train.mean()
    Y_mean = Y_log.mean()

    numerator = ((X_train - X_mean) * (Y_log - Y_mean)).sum()
    denominator = ((X_train - X_mean) ** 2).sum()
    slope = numerator / denominator
    intercept = Y_mean - (slope * X_mean)

    a = np.exp(intercept)
    b = slope

    print("Exponential Regression")
    print("a:", a)
    print("b:", b)
    print(f"Equation: y = {a:.6f} * e^({b:.8f}x)")

    Y_pred = a * np.exp(b * X_test)

    mse = ((Y_test - Y_pred) ** 2).mean()

    ss_res = ((Y_test - Y_pred) ** 2).sum()
    ss_tot = ((Y_test - Y_test.mean()) ** 2).sum()

    r_squared = 1 - (ss_res / ss_tot)

    print("Mean Squared Error:", mse)
    print("R-squared:", r_squared)

    sorted_indices = np.argsort(X_test.values)

    X_sorted = X_test.iloc[sorted_indices]
    Y_sorted = Y_pred.iloc[sorted_indices]

    plt.scatter(X_test, Y_test, color='blue', label='Actual')
    plt.plot(X_sorted, Y_sorted, color='red', linewidth=2, label='Exponential Prediction')
    plt.xlabel("SAT")
    plt.ylabel("GPA")
    plt.title("Exponential Regression Prediction")
    plt.legend()
    plt.grid(True)
    plt.show()


def Logarithmic_Regression():

    df = pd.read_csv("sample.csv")

    X = df['SAT']
    Y = df['GPA']

    if (X <= 0).any():
        print("Logarithmic regression requires positive SAT values.")
        return

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

    X_log = np.log(X_train)

    X_mean = X_log.mean()
    Y_mean = Y_train.mean()

    numerator = ((X_log - X_mean) * (Y_train - Y_mean)).sum()
    denominator = ((X_log - X_mean) ** 2).sum()
    slope = numerator / denominator
    intercept = Y_mean - (slope * X_mean)

    a = intercept
    b = slope

    print("Logarithmic Regression")
    print("a:", a)
    print("b:", b)

    print(f"Equation = {a:.6f} + {b:.6f} * ln(x)")

    Y_pred = a + (b * np.log(X_test))

    mse = ((Y_test - Y_pred) ** 2).mean()

    ss_res = ((Y_test - Y_pred) ** 2).sum()
    ss_tot = ((Y_test - Y_test.mean()) ** 2).sum()

    r_squared = 1 - (ss_res / ss_tot)

    print("Mean Squared Error:", mse)
    print("R-squared:", r_squared)

    sorted_indices = np.argsort(X_test.values)

    X_sorted = X_test.iloc[sorted_indices]
    Y_sorted = Y_pred.iloc[sorted_indices]

    plt.scatter(X_test, Y_test, color='blue', label='Actual')
    plt.plot(X_sorted, Y_sorted, color='red', linewidth=2, label='Logarithmic Prediction')
    plt.xlabel("SAT")
    plt.ylabel("GPA")
    plt.title("Logarithmic Regression Prediction")
    plt.legend()
    plt.grid(True)
    plt.show()


choice = input("What model would you like to use?")
if choice == "Linear".lower():
    Linear_Regression()
elif choice == "Quadratic".lower():
    Quadratic_Regression()
elif choice == "Exponential".lower():
    Exponential_Regression()
elif choice == "Logarithmic".lower():
    Logarithmic_Regression()
else:
    print("Not in the choices")