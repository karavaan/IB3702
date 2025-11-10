import numpy as np

A = np.array([[6., 8., 5., 7.],
                [4., 6., 3., 5.],
                [7., 9., 6., 8.]])

W = np.array([[2., 1.],
                [1., 2.],
                [2., 2.]])

H = np.array([[1.2, 3.1, 1., 2.7],
                [2.2, 1.5, 1.8, 1.3]])


desired = W.transpose() @ A
current = W.transpose() @ W @ H

print("Desired:\n", desired)
print("Current:\n", current)

elementwise_division = desired / current

print("Element-wise division:\n", elementwise_division)

H_update = H * elementwise_division

print("Updated H:\n", H_update)

