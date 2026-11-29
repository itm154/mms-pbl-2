import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from model import calculate_r0, seirp_ode, simulate_i


def main():
    # True parameters from scenarios.toml:
    # [beta, kappa, xi, omega, rho, u, epsilon, gamma]
    true_params = [1.20, 2.00, 0.40, 0.05, 0.20, 0.05, 0.65, 0.30]
    _, _, xi_fixed, omega_fixed, rho_fixed, u_fixed, eps_fixed, _ = true_params

    N = 10000.0
    i0 = 10.0
    y0 = [N - i0, 0.0, i0, 0.0, 0.0]

    t_days = np.arange(0, 60, 1, dtype=float)

    i_clean = simulate_i(t_days, true_params, y0)

    # Add observation noise
    rng = np.random.default_rng(42)
    i_true = rng.poisson(np.maximum(i_clean * 0.5, 0)).astype(float)

    split_idx = int(0.5 * len(t_days))
    t_train, y_train = t_days[:split_idx], i_true[:split_idx]
    t_test, y_test = t_days[split_idx:], i_true[split_idx:]

    i0_train = float(y_train[0])
    y0_train = [N - i0_train, 0.0, i0_train, 0.0, 0.0]  # [S, E, I, R, P]

    # Fit core identifiable rates [beta, kappa, gamma] with known priors fixed
    p0 = [0.5, 1.0, 0.2]
    lower_bounds = [0.0, 0.0, 0.01]
    upper_bounds = [2.0, 3.0, 1.0]

    def unpack(theta):
        beta, kappa, gamma = theta
        return [
            beta,
            kappa,
            xi_fixed,
            omega_fixed,
            rho_fixed,
            u_fixed,
            eps_fixed,
            gamma,
        ]

    def residuals_fn(theta):
        i_pred = simulate_i(t_train, unpack(theta), y0_train)
        if np.any(~np.isfinite(i_pred)):
            return np.full_like(y_train, 1e6)
        return i_pred - y_train

    res = least_squares(
        residuals_fn,
        x0=p0,
        bounds=(lower_bounds, upper_bounds),
        loss="linear",
    )

    popt = unpack(res.x)
    beta, kappa, xi, omega, rho, u, epsilon, gamma = popt
    sol_train_full = solve_ivp(
        fun=lambda t, y: seirp_ode(
            t, y, beta, kappa, xi, omega, rho, u, epsilon, gamma
        ),
        t_span=(float(t_train[0]), float(t_train[-1])),
        y0=y0_train,
        t_eval=t_train,
    )
    y0_test = sol_train_full.y[:, -1]
    i_test_pred = simulate_i(t_test, popt, y0_test)

    # Plot
    plt.figure(figsize=(9, 4))
    plt.scatter(t_days[:split_idx], y_train, s=14, label="Train")
    plt.scatter(t_days[split_idx:], y_test, s=14, color="red", label="Test")
    plt.plot(t_days[:split_idx], sol_train_full.y[2], color="blue", label="Train fit")
    plt.plot(
        t_days[split_idx:],
        i_test_pred,
        color="darkorange",
        linestyle="--",
        label="Test forecast",
    )
    plt.axvline(
        t_days[split_idx], color="gray", linestyle=":", label="Train/Test split"
    )
    plt.title("Active Spreaders Forecast")
    plt.xlabel("Time (days)")
    plt.ylabel("Active spreaders (I)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("test")

    rmse_all = root_mean_squared_error(y_test, i_test_pred)
    mae_all = mean_absolute_error(y_test, i_test_pred)
    r2_all = r2_score(y_test, i_test_pred)

    r0_true = calculate_r0(
        true_params[0],
        true_params[1],
        xi_fixed,
        omega_fixed,
        u_fixed,
        eps_fixed,
        true_params[7],
    )
    r0_pred = calculate_r0(beta, kappa, xi, omega, u, epsilon, gamma)

    print(f"RMSE: {rmse_all:.2f}, MAE: {mae_all:.2f}, R2: {r2_all:.2f}")
    print(f"R0 true: {r0_true:.3f}, R0 pred: {r0_pred:.3f}")
    print(
        f"True [beta, kappa, gamma]:      {[true_params[0], true_params[1], true_params[7]]}"
    )
    print(f"Predicted [beta, kappa, gamma]: {[round(float(x), 4) for x in res.x]}")


if __name__ == "__main__":
    main()
