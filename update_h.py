import numpy as np

A = np.array([[1., 2., 4.],
                [2., 4., 8.],
                [4., 2., 1.]])

W = np.array([[1., 2.],
                [1., 3.],
                [2., 3.]])

H = np.array([[2., 2., 3.],
                [3., 3., 4.]])


desired = W.transpose() @ A
current = W.transpose() @ W @ H

print("Desired:\n", desired)
print("Current:\n", current)

elementwise_division = desired / current

print("Element-wise division:\n", elementwise_division)

H_update = H * elementwise_division

print("Updated H:\n", H_update)

