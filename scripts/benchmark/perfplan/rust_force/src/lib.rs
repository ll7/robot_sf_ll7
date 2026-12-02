//! Diagnostic port of the fast-pysf pedestrian pair force.
use numpy::{ndarray::Array2, IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::f64::consts::{PI, TAU};

fn direction(x: f64, y: f64) -> (f64, f64, f64) {
    if x == 0.0 && y == 0.0 {
        return (x, y, 0.0);
    }
    let distance = (x * x + y * y).sqrt();
    (x / distance, y / distance, distance)
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (positions, velocities, activation_threshold, n, n_prime, lambda_importance, gamma, wrap_theta=false))]
fn social_force<'py>(
    py: Python<'py>,
    positions: PyReadonlyArray2<'py, f64>,
    velocities: PyReadonlyArray2<'py, f64>,
    activation_threshold: f64,
    n: i64,
    n_prime: i64,
    lambda_importance: f64,
    gamma: f64,
    wrap_theta: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let positions = positions.as_array();
    let velocities = velocities.as_array();
    if positions.ncols() != 2 || positions.dim() != velocities.dim() {
        return Err(PyValueError::new_err(
            "positions and velocities must both have shape (N, 2)",
        ));
    }
    let count = positions.nrows();
    let mut result = Array2::<f64>::zeros((count, 2));
    let threshold_squared = activation_threshold * activation_threshold;
    for i in 0..count {
        for j in 0..count {
            if i == j {
                continue;
            }
            let dx = positions[[i, 0]] - positions[[j, 0]];
            let dy = positions[[i, 1]] - positions[[j, 1]];
            if dx * dx + dy * dy > threshold_squared {
                continue;
            }
            let (ux, uy, distance) = direction(dx, dy);
            let dvx = velocities[[j, 0]] - velocities[[i, 0]];
            let dvy = velocities[[j, 1]] - velocities[[i, 1]];
            let (ix, iy, interaction_length) =
                direction(lambda_importance * dvx + ux, lambda_importance * dvy + uy);

            let theta = iy.atan2(ix) - uy.atan2(ux);
            let theta = if wrap_theta {
                (theta + PI).rem_euclid(TAU) - PI
            } else {
                theta
            };
            let sign = if theta >= 0.0 { 1.0 } else { -1.0 };
            let b = gamma * interaction_length + 1e-8;
            let scale = -distance / b;
            let velocity_force = (scale - (n_prime as f64 * b * theta).powi(2)).exp();
            let angle_force = -sign * (scale - (n as f64 * b * theta).powi(2)).exp();
            result[[i, 0]] += ix * velocity_force - iy * angle_force;
            result[[i, 1]] += iy * velocity_force + ix * angle_force;
        }
    }
    Ok(result.into_pyarray(py))
}

#[pymodule]
fn perfplan_rust_force(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(social_force, module)?)
}
