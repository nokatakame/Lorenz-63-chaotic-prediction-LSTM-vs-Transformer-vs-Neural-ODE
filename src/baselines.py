import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

def persistence_baseline(test_raw):
    X_test    = test_raw[:-1]
    Y_test    = test_raw[1:]
    mse       = mean_squared_error(Y_test, X_test)
    print(f"Persistence MSE: {mse:.6f}")
    return mse

def ar_baseline(train_raw, test_raw, order=10):
    def build_features(data, order):
        X, y = [], []
        for i in range(order, len(data) - 1):
            X.append(data[i - order:i].flatten())
            y.append(data[i])
        return np.array(X), np.array(y)

    X_tr, y_tr = build_features(train_raw, order)
    X_te, y_te = build_features(test_raw,  order)

    model = LinearRegression()
    model.fit(X_tr, y_tr)
    mse = mean_squared_error(y_te, model.predict(X_te))
    print(f"AR({order}) MSE: {mse:.6f}")
    return mse

def largest_lyapunov_exponent(trajectory, dt, eps=1e-8, steps=1000):
    lyap_sum = 0.0
    count    = 0
    ref_idx  = 100

    ref   = trajectory[ref_idx].copy()
    diffs = np.linalg.norm(trajectory[:ref_idx - 10] - ref, axis=1)
    nn_idx = np.argmin(diffs)

    for step in range(steps):
        if ref_idx + step >= len(trajectory) or nn_idx + step >= len(trajectory):
            break
        d0 = np.linalg.norm(
            trajectory[ref_idx + step] - trajectory[nn_idx + step]
        )
        if d0 < 1e-12:
            continue
        lyap_sum += np.log(d0 / eps)
        count    += 1

    lam = lyap_sum / (count * dt) if count > 0 else float('nan')
    print(f"Largest Lyapunov exponent: {lam:.4f}  (literature: ~0.906)")
    print(f"Predictability horizon:    ~{1/lam:.2f} time units")
    print(f"In timesteps (dt={dt}):    ~{int(1/lam/dt)} steps")
    return lam

if __name__ == "__main__":
    trajectory = np.load("data/lorenz_trajectory.npy")
    n         = len(trajectory)
    train_raw = trajectory[:int(0.8 * n)]
    test_raw  = trajectory[int(0.9 * n):]

    persistence_baseline(test_raw)
    ar_baseline(train_raw, test_raw)
    largest_lyapunov_exponent(trajectory, dt=0.01)