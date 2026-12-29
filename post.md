---
title: "Extended Kalman Filter in practice: six simulated examples in Python"
description: "How the EKF works, with runnable code and plots for positioning, temperature, battery, radar, tank and vacuum pump problems."
tags: [kalman-filter, python, sensor-fusion, control-systems, estimation]
---

# Extended Kalman Filter in practice: six simulated examples

Sensors are noisy, slow, or unable to measure the thing you care about. An Extended Kalman Filter (EKF) combines a model of the system with those imperfect readings to estimate its state, and reports how uncertain that estimate is.

This post covers the equations, then six simulations. The full code is in [`ekf_examples.py`](ekf_examples.py). All results come from **synthetic data**, not field measurements.

## How it works

The system is described by a motion model and a measurement model:

$$x_k = f(x_{k-1}, u_k) + w_k, \qquad z_k = h(x_k) + v_k$$

where $w_k$ and $v_k$ are zero-mean Gaussian noise with covariances $Q$ and $R$. The filter repeats two steps.

**Predict** where the system should be:

$$\hat{x}_k^- = f(\hat{x}_{k-1}, u_k), \qquad P_k^- = F_k P_{k-1} F_k^T + Q$$

**Correct** that prediction with the new measurement:

$$K_k = P_k^- H_k^T (H_k P_k^- H_k^T + R)^{-1}$$

$$\hat{x}_k = \hat{x}_k^- + K_k \left(z_k - h(\hat{x}_k^-)\right), \qquad P_k = (I - K_k H_k) P_k^-$$

The gain $K_k$ is high when the sensor is more trustworthy than the prediction, and low when it is less so.

The "extended" part is that $f$ and $h$ may be nonlinear. The filter linearises them at the current estimate using the Jacobians $F = \partial f / \partial x$ and $H = \partial h / \partial x$.

The whole correction step is a few lines:

```python
def update(x, P, z, h, R):
    H = jacobian(h, x)
    K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)
    A = np.eye(len(x)) - K @ H
    return x + K @ (z - h(x)), A @ P @ A.T + K @ R @ K.T  # Joseph form
```

The last line uses the Joseph form of the covariance update, which holds up better numerically than the shorter equation above.

## 1. Vehicle positioning

A vehicle has satellite positioning (GNSS, 1 Hz), a gyroscope with a constant bias, and a wheel speed sensor. The satellite signal is lost from 60 s to 80 s. The state is position, heading, speed and gyroscope bias.

![Vehicle position error with a 20 second GNSS outage](images/1_vehicle_error.png)

With signal, RMS position error is **1.5 m**, against 3.5 m for raw fixes. During the outage it is **2.8 m**, against 22.1 m when coasting on the raw sensors from the same starting point. The difference comes largely from the filter having learned the gyroscope bias.

## 2. Temperature of a heated vessel

An NTC thermistor reads the temperature. Its resistance varies exponentially with temperature, so $h$ is nonlinear. The heat-loss coefficient is also estimated, and it jumps at 450 s to mimic damaged insulation.

$$T_k = T_{k-1} + \Delta t \left(1.2u - k_L (T_{k-1} - 25)\right), \qquad R = 10\,\mathrm{k\Omega} \cdot e^{3950 \left(\frac{1}{T + 273.15} - \frac{1}{298.15}\right)}$$

![True, measured and estimated temperature](images/2_temperature.png)

![Estimated heat loss coefficient](images/2_heat_loss.png)

Temperature RMS error after the first 60 s is **1.03 °C**, against 4.55 °C from the sensor alone.

## 3. Battery state of charge

State of charge cannot be measured directly. The model counts current and adds one RC circuit, and the measurement is terminal voltage through a nonlinear open-circuit voltage curve. The filter starts at 60% when the true value is 95%.

![Battery state of charge](images/3_battery.png)

RMS error after 10 minutes is **0.1%**. Current counting alone stays 35% wrong. The 0.1% figure reflects a perfectly known cell model; do not expect it on real cells.

## 4. Radar tracking

The radar measures range and bearing, while the target's motion is modelled in x and y.

![Radar position error](images/4_radar.png)

Position RMS error after 20 s is **11.3 m**, against 41.6 m from raw radar.

## 5. Tank level and blockage

Liquid drains through an outlet: $A\,\dot{L} = q_{in} - c\sqrt{L}$. Only level is measured, and the outlet partly blocks at 350 s.

![Tank level](images/5_tank_level.png)

![Estimated outlet coefficient](images/5_tank_outlet.png)

Level RMS error is **1.1 cm** (sensor: 3.0 cm). The drop in the estimated coefficient $c$ reveals the blockage without a flow meter.

## 6. Vacuum pump wear

A 50 L chamber is pumped down once a day, following $V\,\dot{P} = -SP + Q_{gas}$. The effective pumping speed $S$ starts to fall after day 40.

![Estimated pumping speed over 120 days](images/6_vacuum_pump.png)

Pumping speed RMS error is **0.05 L/s**, against 0.19 L/s from a two-reading calculation each day.

## Where the EKF can fail

- **Wrong model:** the estimate can be confidently wrong.
- **Poor $Q$ and $R$:** output becomes sluggish or jittery.
- **Strong nonlinearity or a bad initial guess:** the filter may diverge. An Unscented Kalman Filter is one alternative.
- **Outliers:** test each innovation and reject implausible measurements.

These simulations are kind to the filter. It is given the correct model structure and noise levels (and, in example 6, the gas load), and there are no outliers. Real hardware will do worse.

## Run it yourself

```bash
pip install numpy matplotlib
python ekf_examples.py
```

The script uses fixed random seeds, averages scores over 100 runs, plots one run, and writes the figures to `images/`. Try changing the noise levels, or give a filter the wrong `R`, and watch what happens.
