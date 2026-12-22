import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import AgglomerativeClustering
n=3
x = np.loadtxt('iris.csv', delimiter=',',skiprows=1,usecols=(0, 1, 2, 3))


center = np.random.random(6)

center_x = center[0:3]*2+5
center_y = center[3:]*2+2.5
label = np.array([0,1,2])
print (center_x, center_y,label)

dist1 = ((x[:,0]-center_x[0])**2)+((x[:,1]-center_y[0])**2)
dist2 = ((x[:,0]-center_x[1])**2)+((x[:,1]-center_y[1])**2)
dist3 = ((x[:,0]-center_x[2])**2)+((x[:,1]-center_y[2])**2)

cluster = np.zeros(150)

for i in range (150):
  if dist1[i] < dist2[i] and dist1[i] < dist3[i]:
    cluster[i] = 0
  elif dist2[i] < dist3[i]:
    cluster[i] = 1
  else:
    cluster[i] = 2


for i in range(3):
  center_x[i]=np.mean(x[cluster==i,0])
  center_y[i]=np.mean(x[cluster==i,1])
  
cluster = AgglomerativeClustering(n_clusters=n, linkage="average").fit_predict(x)

# 描画のためのラベルの付けなおし
print (cluster)


for i in range(n):
    xx = x[(cluster == i)]
    plt.scatter(xx[:,0],xx[:,1])
    
plt.title('average')
plt.show()
