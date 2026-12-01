import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
from regression import run_lasso


# Terminal Design

CYAN = "\033[96m"
RESET = "\033[0m"

LINE = "-" * 65
BORDER = "=" * 65


def header(title):
    print()
    print(f"{CYAN}{title}{RESET}")
    print(LINE)
    print()


def main_title():
    print(f"\n{CYAN}{BORDER}")
    print("GROUP 5".center(65))
    print("LINEAR REGRESSION SIMULATOR".center(65))
    print(f"{BORDER}{RESET}")
    print("APPDAET | SAT and GPA Prediction".center(65))


# Linear Regression

def Linear_Regression():

    X = df[['SAT']]
    Y = df[['GPA']]

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    X_mean = X['SAT'].mean()
    Y_mean = Y['GPA'].mean()

    numearator = ((X_train['SAT'] - X_mean) * (Y_train['GPA'] - Y_mean)).sum()
    denominator = ((X_train['SAT'] - X_mean) ** 2).sum()

    slope = numearator / denominator
    intercept = Y_mean - (slope * X_mean)

    header("02 | LINEAR REGRESSION")

    print("X mean          :", X_mean)
    print("Y mean          :", Y_mean)
    print("Slope value     :", slope)
    print("Intercept value :", intercept)

    print()
    print(f"Equation: y = {intercept:.4f} + {slope:.4f}x")

    Y_pred = intercept + (slope * X_test['SAT'])

    header("03 | ACTUAL GPA")
    print(Y_test)

    header("04 | PREDICTED GPA")
    print(Y_pred)

    header("05 | MODEL PERFORMANCE")

    mse = ((Y_test['GPA'] - Y_pred) ** 2).sum()
    print("MSE       :", mse)

    ss_res = ((Y_test['GPA'] - Y_pred) ** 2).sum()
    ss_tot = ((Y_test['GPA'] - Y_test['GPA'].mean()) ** 2).sum()

    r_squared = 1 - (ss_res / ss_tot)
    print("R-squared :", r_squared)

    plt.scatter(
        X_test['SAT'], Y_test['GPA'],
        color='blue', label='Actual'
    )

    sorted_indices = np.argsort(X_test['SAT'].values)

    X_sorted = X_test['SAT'].iloc[sorted_indices]
    Y_sorted = Y_pred.iloc[sorted_indices]

    plt.plot(
        X_sorted, Y_sorted,
        color='red', linewidth=2, label='Regression Line'
    )

    plt.xlabel('SAT')
    plt.ylabel('GPA')
    plt.title('Linear Regression Prediction')
    plt.legend()
    plt.show()


# Quadratic Regression

def Quadratic_Regression():

    df = pd.read_csv("Sample.csv")

    X = df['SAT']
    Y = df['GPA']

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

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

    header("02 | QUADRATIC REGRESSION")

    print("a :", a)
    print("b :", b)
    print("c :", c)

    print()
    print(f"Equation: y = {a:.6f} + {b:.6f}x + {c:.10f}x²")

    Y_pred = a + (b * X_test) + (c * (X_test ** 2))

    header("03 | MODEL PERFORMANCE")

    mse = ((Y_test - Y_pred) ** 2).mean()

    ss_res = ((Y_test - Y_pred) ** 2).sum()
    ss_tot = ((Y_test - Y_test.mean()) ** 2).sum()

    r_squared = 1 - (ss_res / ss_tot)

    print("Mean Squared Error :", mse)
    print("R-squared          :", r_squared)

    sorted_indices = np.argsort(X_test.values)

    X_sorted = X_test.iloc[sorted_indices]
    Y_sorted = Y_pred.iloc[sorted_indices]

    plt.scatter(X_test, Y_test, color='blue', label='Actual')

    plt.plot(
        X_sorted, Y_sorted,
        color='red', linewidth=2, label='Quadratic Prediction'
    )

    plt.xlabel("SAT")
    plt.ylabel("GPA")
    plt.title("Quadratic Regression Prediction")
    plt.legend()
    plt.grid(True)
    plt.show()


# Exponential Regression

def Exponential_Regression():

    df = pd.read_csv("Sample.csv")

    X = df['SAT']
    Y = df['GPA']

    if (Y <= 0).any():
        print("Exponential regression requires positive GPA values.")
        return

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    Y_log = np.log(Y_train)

    X_mean = X_train.mean()
    Y_mean = Y_log.mean()

    numerator = ((X_train - X_mean) * (Y_log - Y_mean)).sum()
    denominator = ((X_train - X_mean) ** 2).sum()

    slope = numerator / denominator
    intercept = Y_mean - (slope * X_mean)

    a = np.exp(intercept)
    b = slope

    header("02 | EXPONENTIAL REGRESSION")

    print("a :", a)
    print("b :", b)

    print()
    print(f"Equation: y = {a:.6f} * e^({b:.8f}x)")

    Y_pred = a * np.exp(b * X_test)

    header("03 | MODEL PERFORMANCE")

    mse = ((Y_test - Y_pred) ** 2).mean()

    ss_res = ((Y_test - Y_pred) ** 2).sum()
    ss_tot = ((Y_test - Y_test.mean()) ** 2).sum()

    r_squared = 1 - (ss_res / ss_tot)

    print("Mean Squared Error :", mse)
    print("R-squared          :", r_squared)

    sorted_indices = np.argsort(X_test.values)

    X_sorted = X_test.iloc[sorted_indices]
    Y_sorted = Y_pred.iloc[sorted_indices]

    plt.scatter(X_test, Y_test, color='blue', label='Actual')

    plt.plot(
        X_sorted, Y_sorted,
        color='red', linewidth=2, label='Exponential Prediction'
    )

    plt.xlabel("SAT")
    plt.ylabel("GPA")
    plt.title("Exponential Regression Prediction")
    plt.legend()
    plt.grid(True)
    plt.show()


# Logarithmic Regression

def Logarithmic_Regression():

    df = pd.read_csv("Sample.csv")

    X = df['SAT']
    Y = df['GPA']

    if (X <= 0).any():
        print("Logarithmic regression requires positive SAT values.")
        return

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    X_log = np.log(X_train)

    X_mean = X_log.mean()
    Y_mean = Y_train.mean()

    numerator = ((X_log - X_mean) * (Y_train - Y_mean)).sum()
    denominator = ((X_log - X_mean) ** 2).sum()

    slope = numerator / denominator
    intercept = Y_mean - (slope * X_mean)

    a = intercept
    b = slope

    header("02 | LOGARITHMIC REGRESSION")

    print("a :", a)
    print("b :", b)

    print()
    print(f"Equation = {a:.6f} + {b:.6f} * ln(x)")

    Y_pred = a + (b * np.log(X_test))

    header("03 | MODEL PERFORMANCE")

    mse = ((Y_test - Y_pred) ** 2).mean()

    ss_res = ((Y_test - Y_pred) ** 2).sum()
    ss_tot = ((Y_test - Y_test.mean()) ** 2).sum()

    r_squared = 1 - (ss_res / ss_tot)

    print("Mean Squared Error :", mse)
    print("R-squared          :", r_squared)

    sorted_indices = np.argsort(X_test.values)

    X_sorted = X_test.iloc[sorted_indices]
    Y_sorted = Y_pred.iloc[sorted_indices]

    plt.scatter(X_test, Y_test, color='blue', label='Actual')

    plt.plot(
        X_sorted, Y_sorted,
        color='red', linewidth=2, label='Logarithmic Prediction'
    )

    plt.xlabel("SAT")
    plt.ylabel("GPA")
    plt.title("Logarithmic Regression Prediction")
    plt.legend()
    plt.grid(True)
    plt.show()


# LASSO Regression

def Lasso_Regression():

    X = df['SAT']
    Y = df['GPA']

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    lambda_value = 0.1

    result = run_lasso(
        X_train.tolist(),
        Y_train.tolist(),
        lambda_value=lambda_value
    )

    intercept = result['intercept']
    slope = result['slope']

    Y_pred = intercept + slope * X_test

    header("02 | LASSO REGRESSION")

    print("Lambda          :", lambda_value)
    print("Slope value     :", slope)
    print("Intercept value :", intercept)

    print()
    print(f"Equation: y = {intercept:.4f} + {slope:.4f}x")

    header("03 | ACTUAL GPA")
    print(Y_test)

    header("04 | PREDICTED GPA")
    print(Y_pred)

    header("05 | MODEL PERFORMANCE")

    print("Mean Squared Error :", mean_squared_error(Y_test, Y_pred))
    print("R-squared          :", r2_score(Y_test, Y_pred))

    sorted_indices = np.argsort(X_test.values)

    X_sorted = X_test.iloc[sorted_indices]
    Y_sorted = Y_pred.iloc[sorted_indices]

    plt.scatter(X_test, Y_test, color='blue', label='Actual')

    plt.plot(
        X_sorted, Y_sorted,
        color='red', linewidth=2, label='LASSO Prediction'
    )

    plt.xlabel('SAT')
    plt.ylabel('GPA')
    plt.title('LASSO Regression Prediction')
    plt.legend()
    plt.grid(True)
    plt.show()


# Main Menu

main_title()

df = pd.read_csv("Sample.csv")

header("01 | DATASET")
print(df)

header("AVAILABLE REGRESSION MODELS")

print("  [1]  Linear Regression")
print("  [2]  Quadratic Regression")
print("  [3]  Exponential Regression")
print("  [4]  Logarithmic Regression")
print("  [5]  LASSO Regression")

print()
print(LINE)
print()

choice = input("What model would you like to use? ")

if choice == "1" or choice == "linear":
    Linear_Regression()

elif choice == "2" or choice == "quadratic":
    Quadratic_Regression()

elif choice == "3" or choice == "exponential":
    Exponential_Regression()

elif choice == "4" or choice == "logarithmic":
    Logarithmic_Regression()

elif choice == "5" or choice == "lasso":
    Lasso_Regression()

else:
    print("Not in the choices")
