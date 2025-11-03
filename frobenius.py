import numpy as np

# Example matrix
V = np.array([[5, 3, 0, 1],
              [4, 0, 0, 1],
              [1, 1, 0, 5],
              [1, 0, 0, 4],
              [0, 1, 5, 4]], dtype=float)

r = 2
max_iter = 20

np.random.seed(0)
m, n = V.shape
W = np.random.rand(m, r)
H = np.random.rand(r, n)

# Iterations
for i in range(1, max_iter + 1):
    H *= (W.T @ V) / (W.T @ W @ H + 1e-10)
    W *= (V @ H.T) / (W @ H @ H.T + 1e-10)
    
    V_approx = W @ H
    fro_error = np.linalg.norm(V - V_approx, 'fro')
    
    if i % 5 == 0 or i == 1:
        print(f"Iteration {i}")
        print("W:\n", np.array2string(W, precision=3, suppress_small=True, floatmode='fixed'))
        print("H:\n", np.array2string(H, precision=3, suppress_small=True, floatmode='fixed'))
        print("Frobenius norm error:", round(fro_error, 3), "\n")
print("V_approx:\n", np.array2string(V_approx, precision=3, suppress_small=True, floatmode='fixed'))