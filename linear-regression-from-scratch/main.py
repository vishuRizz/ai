import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

df = pd.read_csv('data.csv')
print(df.head())

def loss_function(m, b, points):
    total_error = 0
    for i in range(len(points)):
        x = points.iloc[i, 0]
        y = points.iloc[i, 1]
        total_error += (y - (m*x + b)) ** 2
    return total_error / float(len(points))

print(loss_function(1, 0, df))


def gradient_descent(m_now, b_now, L, points):
    m_gradient = 0
    b_gradient = 0
    n = len(points)
    for i in range(n):
        x = points.iloc[i, 0]
        y = points.iloc[i, 1]
        m_gradient += -(2/n) * (y - (m_now * x + b_now)) * x
        b_gradient += -(2/n) * (y - (m_now * x + b_now))
    new_m = m_now - L * m_gradient
    new_b = b_now - L * b_gradient
    return new_m, new_b

m = 0
b = 0
L = 0.001
epochs = 10000
for i in range(epochs):
    if i % 100 == 0:
        print(f"Epoch {i} - m: {m}, b: {b}, loss: {loss_function(m, b, df)}")
    m, b = gradient_descent(m, b, L, df)

print(m, b)

plt.scatter(df['studytime'], df['score'])
plt.plot(list(range(0, 20)), [m*x + b for x in range(0, 20)])
plt.show()