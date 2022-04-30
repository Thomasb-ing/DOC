# from scipy.stats import multivariate_normal
import numpy as np
import matplotlib.pyplot as plt


means=np.array([2,2])
covs=np.array([[1,0],[0,1]])


clust1=np.random.multivariate_normal(means, covs, 500).T

means2=np.array([7,7])
covs2=np.array([[1.5,0],[0,9]])
clust2=np.random.multivariate_normal(means2, covs2, 500).T

means3=np.array([1,8])
covs3=np.array([[10,0],[0,5]])
clust3=np.random.multivariate_normal(means3, covs3, 500).T


plt.scatter(clust3[0],clust3[1], marker='*',linewidths=0.5)
plt.scatter(clust2[0],clust2[1], marker='^',linewidths=0.5)
plt.scatter(clust1[0],clust1[1], marker='o',linewidths=0.5)

plt.show()
