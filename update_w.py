import numpy as np

A = np.array([[1., 2., 4.],
                [2., 4., 8.],
                [4., 2., 1.]])

W = np.array([[1., 2.],
                [1., 3.],
                [2., 3.]])

H = np.array([[2., 2., 3.],
                [3., 3., 4.]])


desired = A @ H.transpose()
current = W @ H @ H.transpose()

print("Desired:\n", desired)
print("Current:\n", current)

elementwise_division = desired / current

print("Element-wise division:\n", elementwise_division)

W_update = W * elementwise_division
print("Updated W:\n", W_update)
