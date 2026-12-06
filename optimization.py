"""Scenario simulation, sensitivity, business thresholds and constrained optimization."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

DEFAULT_PARAMETERS = {
    "InStoreShare": 0.30,
    "UE_share": 0.35,
    "DD_share": 0.20,
    "SD_share": 0.15,
    "CommissionRate": 0.28,
    "DeliveryCostPerOrder": 3.25,
    "DeliveryRadiusKM": 10.0,
    "GrowthFactor": 1.05,
}
SHARE_KEYS = ["InStoreShare", "UE_share", "DD_share", "SD_share"]


def validate_channel_mix(*shares):
    if (
        len(shares) != 4
        or any(not np.isfinite(float(x)) or float(x) < 0 or float(x) > 1 for x in shares)
        or not np.isclose(sum(float(x) for x in shares), 1.0, atol=1e-5)
    ):
        raise ValueError("Channel shares must be between 0 and 1 and sum to 100%.")
    return True


def create_scenario(base_parameters=None, **overrides):
    params = DEFAULT_PARAMETERS.copy()
    params.update(base_parameters or {})
    params.update(overrides)
    validate_channel_mix(*(params[key] for key in SHARE_KEYS))
    if (
        not 0 <= params["CommissionRate"] <= 0.8
        or params["DeliveryCostPerOrder"] < 0
        or params["DeliveryRadiusKM"] < 0
        or params["GrowthFactor"] <= 0
    ):
        raise ValueError("Invalid scenario operating parameter.")
    return params


def _scenario_row(base_features, params):
    row = (
        base_features.iloc[[0]].copy()
        if isinstance(base_features, pd.DataFrame)
        else pd.DataFrame([base_features])
    )
    # Convert numeric features to float to support decimal scenario values.
    numeric_columns = row.select_dtypes(include=[np.number]).columns
    row = row.astype({
        column: "float64"
        for column in numeric_columns
    })

    mapping = {
        "InStoreShare": "InStoreShareActual",
        "UE_share": "UberEatsShareActual",
        "DD_share": "DoorDashShareActual",
        "SD_share": "SelfDeliveryShareActual",
    }
    for key, column in mapping.items():
        if column in row.columns:
            row.loc[:, column] = params[key]

    direct = {
        "CommissionRate": "CommissionRate",
        "DeliveryCostPerOrder": "DeliveryCostPerOrder",
        "DeliveryRadiusKM": "DeliveryRadiusKM",
        "GrowthFactor": "GrowthFactor",
    }
    for key, column in direct.items():
        if column in row.columns:
            row.loc[:, column] = params[key]

    interactions = {
        "CommissionCostRatio": params["CommissionRate"] * params["UE_share"],
        "CommissionShareInteraction": params["CommissionRate"] * params["UE_share"],
        "SelfDeliveryCostImpact": params["DeliveryCostPerOrder"] * params["SD_share"],
        "DeliveryCostShareInteraction": params["DeliveryCostPerOrder"] * params["SD_share"],
    }
    for column, value in interactions.items():
        if column in row.columns:
            row.loc[:, column] = value

    if "GrowthAdjustedDemand" in row.columns and "MonthlyOrders" in row.columns:
        row.loc[:, "GrowthAdjustedDemand"] = row["MonthlyOrders"] * params["GrowthFactor"]
    if (
        "EstimatedMonthlyRevenue" in row.columns
        and "AOV" in row.columns
        and "MonthlyOrders" in row.columns
    ):
        row.loc[:, "EstimatedMonthlyRevenue"] = (
            row["AOV"] * row["MonthlyOrders"] * params["GrowthFactor"]
        )
    if "TotalDeliveryOrders" in row.columns and "MonthlyOrders" in row.columns:
        row.loc[:, "TotalDeliveryOrders"] = row["MonthlyOrders"] * (
            params["UE_share"] + params["DD_share"] + params["SD_share"]
        )
    if "AverageDeliveryShare" in row.columns:
        row.loc[:, "AverageDeliveryShare"] = (
            params["UE_share"] + params["DD_share"] + params["SD_share"]
        )

    # Recalculate this engineered feature so a scenario does not retain
    # the original self-delivery cost ratio after its cost/share changes.
    if (
        "SelfDeliveryCostRevenueRatio" in row.columns
        and "AOV" in row.columns
        and "GrowthFactor" in row.columns
    ):
        aov = float(row["AOV"].iloc[0])
        growth = float(params["GrowthFactor"])
        denominator = max(aov * growth, 1e-9)
        row.loc[:, "SelfDeliveryCostRevenueRatio"] = (
            params["DeliveryCostPerOrder"] * params["SD_share"] / denominator
        )
    return row


def predict_scenario_profit(model, scenario_parameters, base_features):
    params = create_scenario(scenario_parameters)
    return float(model.predict(_scenario_row(base_features, params))[0])


def predict_interval(model, scenario_parameters, base_features, lower_residual=0, upper_residual=0):
    prediction = predict_scenario_profit(model, scenario_parameters, base_features)
    return {
        "prediction": prediction,
        "lower_90": prediction + lower_residual,
        "upper_90": prediction + upper_residual,
    }


def compare_scenarios(model, base_features, scenarios, base_parameters=None):
    baseline_parameters = create_scenario(base_parameters)
    baseline_profit = predict_scenario_profit(model, baseline_parameters, base_features)
    rows = [{
        "Scenario": "Baseline",
        "PredictedProfit": baseline_profit,
        "ProfitChange": 0.0,
        "ChangePercentage": 0.0,
    }]
    for name, changes in scenarios.items():
        params = create_scenario(baseline_parameters, **changes)
        prediction = predict_scenario_profit(model, params, base_features)
        difference = prediction - baseline_profit
        rows.append({
            "Scenario": name,
            "PredictedProfit": prediction,
            "ProfitChange": difference,
            "ChangePercentage": difference / abs(baseline_profit) * 100
            if baseline_profit else 0.0,
        })
    return pd.DataFrame(rows)


def optimize_channel_mix(
    model,
    base_features,
    commission_rate=0.28,
    delivery_cost=3.25,
    delivery_radius=10,
    growth_factor=1.05,
    base_parameters=None,
):
    """Optimize the channel mix, retaining the supplied baseline as a guaranteed candidate."""
    baseline = create_scenario(base_parameters)
    baseline.update({
        "CommissionRate": float(commission_rate),
        "DeliveryCostPerOrder": float(delivery_cost),
        "DeliveryRadiusKM": float(delivery_radius),
        "GrowthFactor": float(growth_factor),
    })
    baseline = create_scenario(baseline)
    initial = np.array([baseline[key] for key in SHARE_KEYS], dtype=float)

    def evaluate(shares):
        shares = np.asarray(shares, dtype=float)
        if np.any(shares < 0) or not np.isfinite(shares).all() or shares.sum() <= 0:
            return -np.inf
        shares = np.clip(shares, 0, 1)
        shares /= shares.sum()
        params = dict(baseline)
        params.update(dict(zip(SHARE_KEYS, shares)))
        try:
            return predict_scenario_profit(model, params, base_features)
        except (ValueError, FloatingPointError):
            return -np.inf

    baseline_profit = evaluate(initial)
    best_shares = initial.copy()
    best_profit = baseline_profit

    # Try constrained optimization; tree models may have a discontinuous objective.
    def objective(shares):
        value = evaluate(shares)
        return -value if np.isfinite(value) else 1e20

    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0, 1)] * 4,
        constraints=[{"type": "eq", "fun": lambda shares: np.sum(shares) - 1}],
        options={"maxiter": 300, "ftol": 1e-9},
    )
    if result.success and np.isfinite(result.fun):
        candidate = np.clip(result.x, 0, 1)
        candidate /= candidate.sum()
        candidate_profit = evaluate(candidate)
        if candidate_profit > best_profit:
            best_shares, best_profit = candidate, candidate_profit

    # Include reproducible feasible candidates and never return less than baseline.
    rng = np.random.default_rng(42)
    candidates = rng.dirichlet(np.ones(4), size=5000)
    candidates = np.vstack([initial, candidates])
    for candidate in candidates:
        candidate_profit = evaluate(candidate)
        if candidate_profit > best_profit:
            best_shares, best_profit = candidate.copy(), candidate_profit

    output = dict(zip(SHARE_KEYS, [float(value) for value in best_shares]))
    output.update({
        "PredictedProfit": float(best_profit),
        "BaselinePredictedProfit": float(baseline_profit),
        "OptimizationUplift": float(best_profit - baseline_profit),
        "OptimizationMethod": (
            "SLSQP + feasible simplex search"
            if result.success else "Feasible simplex search"
        ),
    })
    return output


def commission_sensitivity(model, base_features, commission_rates=None, base_parameters=None):
    rates = np.asarray(
        commission_rates if commission_rates is not None else np.linspace(0.05, 0.50, 19),
        dtype=float,
    )
    baseline = create_scenario(base_parameters)
    return pd.DataFrame([
        {
            "CommissionRate": float(rate),
            "PredictedProfit": predict_scenario_profit(
                model, {**baseline, "CommissionRate": float(rate)}, base_features
            ),
        }
        for rate in rates
    ])


def delivery_cost_sensitivity(model, base_features, delivery_costs=None, base_parameters=None):
    costs = np.asarray(
        delivery_costs if delivery_costs is not None else np.linspace(0, 10, 21),
        dtype=float,
    )
    baseline = create_scenario(base_parameters)
    return pd.DataFrame([
        {
            "DeliveryCostPerOrder": float(cost),
            "PredictedProfit": predict_scenario_profit(
                model, {**baseline, "DeliveryCostPerOrder": float(cost)}, base_features
            ),
        }
        for cost in costs
    ])


def break_even_commission_rate(model, base_features, base_parameters=None):
    params = create_scenario(base_parameters)
    grid = np.linspace(0, 0.8, 81)
    profits = [
        predict_scenario_profit(model, {**params, "CommissionRate": float(rate)}, base_features)
        for rate in grid
    ]
    zero_crossing = None
    for index in range(1, len(grid)):
        y0, y1 = profits[index - 1], profits[index]
        if y0 == 0:
            zero_crossing = float(grid[index - 1])
            break
        if y0 * y1 < 0:
            zero_crossing = float(
                grid[index - 1] + (0 - y0) * (grid[index] - grid[index - 1]) / (y1 - y0)
            )
            break

    zero_commission_profit = profits[0]
    required_profit = 0.95 * zero_commission_profit
    safe_rates = [
        rate for rate, profit in zip(grid, profits)
        if profit >= required_profit
    ] if zero_commission_profit >= 0 else [
        rate for rate, profit in zip(grid, profits)
        if profit >= zero_commission_profit
    ]
    return {
        "break_even_commission_rate": zero_crossing,
        "safe_commission_ceiling": float(max(safe_rates)) if safe_rates else 0.0,
        "commission_curve": pd.DataFrame({
            "CommissionRate": grid,
            "PredictedProfit": profits,
        }),
    }


def self_delivery_threshold(model, base_features, base_parameters=None):
    """Find the highest self-delivery cost retaining at least 95% of matched alternative profit."""
    params = create_scenario(base_parameters)
    current_sd = params["SD_share"]
    aggregator_total = params["UE_share"] + params["DD_share"]

    if current_sd <= 0 or aggregator_total <= 0:
        return {
            "maximum_tolerable_delivery_cost": 0.0,
            "curve": pd.DataFrame(columns=["DeliveryCostPerOrder", "PredictedProfit", "AlternativeProfit"]),
        }

    # Move the self-delivery share to aggregators in their existing relative proportions.
    alternative = dict(params)
    alternative["UE_share"] += current_sd * params["UE_share"] / aggregator_total
    alternative["DD_share"] += current_sd * params["DD_share"] / aggregator_total
    alternative["SD_share"] = 0.0
    alternative_profit = predict_scenario_profit(model, alternative, base_features)

    costs = np.linspace(0, 12, 121)
    values = []
    for cost in costs:
        current = dict(params)
        current["DeliveryCostPerOrder"] = float(cost)
        values.append(predict_scenario_profit(model, current, base_features))

    required_profit = 0.95 * alternative_profit
    viable = [
        float(cost) for cost, profit in zip(costs, values)
        if profit >= required_profit
    ]
    return {
        "maximum_tolerable_delivery_cost": max(viable) if viable else 0.0,
        "alternative_aggregator_profit": float(alternative_profit),
        "curve": pd.DataFrame({
            "DeliveryCostPerOrder": costs,
            "PredictedProfit": values,
            "AlternativeProfit": alternative_profit,
        }),
    }


def calculate_required_kpis(model, base_features, optimized_result, scenario=None):
    params = create_scenario(scenario)
    baseline_profit = predict_scenario_profit(model, params, base_features)
    optimized_profit = float(optimized_result["PredictedProfit"])
    efficiency = (
        baseline_profit / optimized_profit * 100.0
        if optimized_profit > 0 else 0.0
    )
    aov = (
        float(base_features.iloc[0].get("AOV", 1))
        if isinstance(base_features, pd.DataFrame) else 1.0
    )
    cost_pressure = (
        params["CommissionRate"] * params["UE_share"]
        + params["DeliveryCostPerOrder"] * params["SD_share"] / max(aov, 1e-9)
    )
    return {
        "Predicted Net Profit": float(baseline_profit),
        "Profit Sensitivity Index": float(cost_pressure),
        "Channel Mix Efficiency Score": float(efficiency),
        "Optimization Uplift (%)": (
            float((optimized_profit - baseline_profit) / abs(baseline_profit) * 100)
            if baseline_profit else 0.0
        ),
    }


def generate_recommendations(baseline_profit, optimized_result, commission_rate, delivery_cost):
    uplift = (
        (optimized_result["PredictedProfit"] - baseline_profit) / abs(baseline_profit) * 100
        if baseline_profit else 0
    )
    recommendations = [
        f"Modelled channel mix indicates an estimated {uplift:.1f}% profit uplift versus the selected baseline."
        if uplift > 0
        else "The tested optimized mix does not improve predicted profit over the baseline."
    ]
    if commission_rate > 0.30:
        recommendations.append("Negotiate or review aggregator commission; current rate is above 30%.")
    if delivery_cost > 5:
        recommendations.append("Review self-delivery route density and per-order logistics cost.")
    recommendations.append(
        "Treat the result as a model-based decision scenario and pilot operationally before rollout."
    )
    return recommendations


# ==================== END OF FILE ====================
