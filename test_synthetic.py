import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from model import calculate_r0, simulate_i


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
    peak_day = int(i_clean.argmax())

    # Add observation noise
    rng = np.random.default_rng(42)
    i_true = rng.poisson(np.maximum(i_clean, 0)).astype(float)

    plt.figure(figsize=(9, 4))
    plt.scatter(t_days, i_true, s=14, color="black", alpha=0.6, label="Observed")

    train_cutoff = [peak_day + 10, peak_day - 2, peak_day - 4, peak_day - 6]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for idx, cutoff_day in enumerate(train_cutoff):
        color = colors[idx % len(colors)]
        t_train, y_train = t_days[:cutoff_day], i_true[:cutoff_day]
        t_test, y_test = t_days[cutoff_day:], i_true[cutoff_day:]

        i0_train = float(y_train[0])
        y0_train = [N - i0_train, 0.0, i0_train, 0.0, 0.0]  # [S, E, I, R, P]

        # Fit core identifiable rates [beta, kappa, gamma]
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
        i_pred_full = simulate_i(t_days, popt, y0_train)
        i_train_pred = i_pred_full[:cutoff_day]
        i_test_pred = i_pred_full[cutoff_day:]

        # Plot
        plt.plot(
            t_days[:cutoff_day],
            i_train_pred,
            color=color,
            label=f"Train cutoff @ day {cutoff_day}",
        )
        plt.plot(
            t_days[cutoff_day - 1 :],
            i_pred_full[cutoff_day - 1 :],
            color=color,
            linestyle="--",
        )
        plt.axvline(t_days[cutoff_day], color=color, linestyle=":", alpha=0.5)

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

        print(f"Train cutoff at day {cutoff_day}")
        print(f"RMSE: {rmse_all:.2f}, MAE: {mae_all:.2f}, R2: {r2_all:.2f}")
        print(f"R0 true: {r0_true:.3f}, R0 pred: {r0_pred:.3f}")
        print(
            f"True [beta, kappa, gamma]:      {[true_params[0], true_params[1], true_params[7]]}"
        )
        print(f"Predicted [beta, kappa, gamma]: {[round(float(x), 4) for x in res.x]}")

    plt.title("Active Spreaders Forecast")
    plt.xlabel("Time (days)")
    plt.ylabel("Active spreaders (I)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("test")


if __name__ == "__main__":
    main()
