import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import distance

# 期待値と分散共分散行列の準備
mean1 = np.array([3, 5])
cov1 = np.array([[2, -0.5], [-0.5, 2]])

mean2 = np.array([0,0])
cov2 = np.array([[2,-1.8],[-1.8,2]])

# numpy を用いた生成
data_1 = np.random.multivariate_normal(mean1, cov1, size=80)
data_2 = np.random.multivariate_normal(mean2, cov2, size=80)

plt.xlim([-4,8])
plt.ylim([-4,8])

plt.scatter(data_1[:,0],data_1[:,1])
plt.scatter(data_2[:,0],data_2[:,1])

plt.show()

# 分散共分散行列と逆行列の計算
cov1 = np.cov(data_1.T)
cov1_i = np.linalg.pinv(cov1)
cov2 = np.cov(data_2.T)
cov2_i = np.linalg.pinv(cov2)
average1_x = np.average(data_1[:,0])
average1_y = np.average(data_1[:,1])
center1 = [average1_x, average1_y]
average2_x = np.average(data_2[:,0])
average2_y = np.average(data_2[:,1])
center2 = [average2_x, average2_y]

# 格子点を生成
dx = np.linspace(-4,10,50)
dy = np.linspace(-4,10,50)

plt.scatter(data_1[:,0],data_1[:,1])
plt.scatter(data_2[:,0],data_2[:,1])

for y in range (50):
    for x in range(50):

        p = [dx[x],dy[y]]

        # クラス1とクラス2の平均からの距離を求める
        d1 = distance.mahalanobis(center1,p,cov1_i)
        d2 = distance.mahalanobis(center2,p,cov2_i)
        # d1 = distance.euclidean(center1,p)
        # d2 = distance.euclidean(center2,p)

        # 近い方のクラスに判定する

        if(d1<d2):
            plt.scatter(dx[x],dy[y],c="green",marker=".",alpha=0.5)
        else:
            plt.scatter(dx[x],dy[y],c="red",marker=".",alpha=0.5)

plt.show()