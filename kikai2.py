import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("kadaiyoudata.csv", header=None)

# 1. 各次数のフィッティング係数を計算
res1 = np.polyfit(df[0], df[1], 1)
res2 = np.polyfit(df[0], df[1], 2)
res3 = np.polyfit(df[0], df[1], 3)
res4 = np.polyfit(df[0], df[1], 4)
res5 = np.polyfit(df[0], df[1], 5)
res10 = np.polyfit(df[0], df[1], 10)

# 多項式オブジェクトを作成
p1 = np.poly1d(res1)
p2 = np.poly1d(res2)
p3 = np.poly1d(res3)
p4 = np.poly1d(res4)
p5 = np.poly1d(res5)
p10 = np.poly1d(res10)

# --------------------------------------------------
# 【追加箇所】実データに対する二乗誤差の和（SSE）を計算
# --------------------------------------------------
x_real = df[0]  # 実データのX座標
y_real = df[1]  # 実データのY座標（正解値）

sse1 = np.sum((y_real - p1(x_real)) ** 2)
sse2 = np.sum((y_real - p2(x_real)) ** 2)
sse3 = np.sum((y_real - p3(x_real)) ** 2)
sse4 = np.sum((y_real - p4(x_real)) ** 2)
sse5 = np.sum((y_real - p5(x_real)) ** 2)
sse10 = np.sum((y_real - p10(x_real)) ** 2)

print("--- 各次数の二乗誤差の和（SSE） ---")
print(f" 1次: {sse1:.6f}")
print(f" 2次: {sse2:.6f}")
print(f" 3次: {sse3:.6f}")
print(f" 4次: {sse4:.6f}")
print(f" 5次: {sse5:.6f}")
print(f"10次: {sse10:.6f}")
print("-----------------------------------")

# 2. グラフ描画用のデータを作成
x = np.linspace(0, 1, 100)

y1 = p1(x)
y2 = p2(x)
y3 = p3(x)
y4 = p4(x)
y5 = p5(x)
y10 = p10(x)

# 3. グラフのプロット
plt.scatter(df[0], df[1], label="Original")
plt.plot(x, y1, label="1")
plt.plot(x, y2, label="2")
plt.plot(x, y3, label="3")
plt.plot(x, y4, label="4")
plt.plot(x, y5, label="5")
plt.plot(x, y10, label="10")

plt.ylim(0, 10)
plt.legend()
plt.show()