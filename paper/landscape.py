"""Numerical scan used in Fig. 13."""

from typing import Callable

import numpy as np


def get_A_B_Z(
    a_min: float,
    a_max: float,
    a_step: int,
    b_min: float,
    b_max: float,
    b_step: int,
    f: Callable[[float, float], float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Create meshgrid for a and b values
    a_range = np.linspace(a_min, a_max, a_step)
    b_range = np.linspace(b_min, b_max, b_step)
    A, B = np.meshgrid(a_range, b_range)

    # Calculate p_idle for each combination
    Z = np.zeros_like(A)
    for i in range(len(a_range)):
        for j in range(len(b_range)):
            Z[j, i] = f(A[j, i], B[j, i])
    return A, B, Z


def compute_steepest_descent_path(
    f: Callable[[float, float], float],
    a_start: float,
    b_start: float,
    a_min: float,
    a_max: float,
    b_min: float,
    b_max: float,
    f_target_min_val: float,
    learning_rate: float,
    epsilon: float,
    max_iterations: int = 1000,
    verbose: bool = False,
) -> list[tuple[float, float, float]]:
    """
    Compute steepest descent path for a given 2D function.

    Args:
        f: function that takes (a,b) as input
        a_min, a_max: bounds for parameter a
        b_min, b_max: bounds for parameter b
        f_target_min_val: stopping criterion for minimum f value
        learning_rate: step size for gradient descent
        epsilon: stopping criterion for minimum gradient magnitude
        max_iterations: maximum number of iterations to prevent infinite loops

    Returns:
        list of (a, b, f(a,b)) tuples representing the path
    """

    def numerical_gradient(a, b, h=1e-4):
        # Calculate partial derivatives using finite differences
        df_da = (f(a + h, b) - f(a - h, b)) / (2 * h)
        df_db = (f(a, b + h) - f(a, b - h)) / (2 * h)
        return np.array([df_da, df_db])

    # Start from a point with high p_idle
    a = a_start
    b = b_start
    current_val = f(a, b)

    path = [(a, b, current_val)]

    # Track previous values to detect oscillations or lack of progress
    prev_val = current_val + 1  # Initialize to something different
    stagnation_counter = 0
    stagnation_threshold = 100  # Number of iterations with minimal progress before stopping

    iteration = 0
    while current_val > f_target_min_val:
        # Break if max iterations reached
        iteration += 1
        if iteration >= max_iterations:
            print(f"Stopping: reached maximum iterations ({max_iterations})")
            break

        # Calculate gradient and its magnitude
        grad = numerical_gradient(a, b)
        grad_magnitude = np.linalg.norm(grad)

        # Break if gradient is too small
        if grad_magnitude < epsilon:
            if verbose:
                print(f"Stopping: gradient magnitude ({grad_magnitude}) below threshold ({epsilon})")
            break

        # Check if we're making meaningful progress
        if abs(prev_val - current_val) < 1e-6:
            stagnation_counter += 1
            if stagnation_counter >= stagnation_threshold:
                if verbose:
                    print(f"Stopping: stagnated for {stagnation_threshold} iterations")
                break
        else:
            stagnation_counter = 0

        prev_val = current_val

        # Update a and b in the direction of steepest descent
        a -= learning_rate * grad[0] / grad_magnitude
        b -= learning_rate * grad[1] / grad_magnitude

        # Ensure a and b stay within bounds
        if a <= a_min or a >= a_max or b <= b_min or b >= b_max:
            if verbose:
                print(f"Stopping: reached boundary, a={a:.6f}, b={b:.6f}")
            break
        # a = max(a_min, min(a_max, a))
        # b = max(b_min, min(b_max, b))

        current_val = f(a, b)
        if verbose:
            print(f"Iteration {iteration}: a={a:.6f}, b={b:.6f}, val={current_val:.6f}")
        path.append((a, b, current_val))

        # If we've hit the boundary and the gradient points outward, we might get stuck
        at_boundary = a == a_min or a == a_max or b == b_min or b == b_max
        if at_boundary and stagnation_counter > stagnation_threshold // 2:
            if verbose:
                print("Stopping: reached boundary and progress is slow")
            break

    return path


def sample_on_path(
    path: list[tuple[float, float, float]],
    multiple_of: float,
    p_min: float | None = None,
    p_max: float | None = None,
) -> list[tuple[float, float, float]]:
    """Sample points on the path, ensuring one closest point for each multiple of target_step.

    Args:
        path: List of (a,b,p) tuples representing points on the path

    Returns:
        List of (a,b,p) tuples, one closest to each multiple of target_step
    """
    target_step = multiple_of

    # Get min and max p values from path
    p_values = [point[2] for point in path]
    p_min = min(p_values) if p_min is None else p_min
    p_max = max(p_values) if p_max is None else p_max

    # Generate all multiples of target_step within the range
    multiples = np.arange(
        np.ceil(p_min / target_step) * target_step,
        np.floor(p_max / target_step) * target_step + target_step / 2,
        target_step,
    )

    sampled_points = []
    for target_p in multiples:
        # Find the point with p value closest to this multiple
        closest_point = min(path, key=lambda point: abs(point[2] - target_p))
        sampled_points.append(closest_point)

    # Sort by p value to maintain order
    sampled_points.sort(key=lambda point: point[2])

    # Deduplicate points with the same p value (keeping the first occurrence)
    deduplicated_points = []
    seen_p_values = set()

    for point in sampled_points:
        p_value = point[2]
        if p_value not in seen_p_values:
            deduplicated_points.append(point)
            seen_p_values.add(p_value)

    return deduplicated_points
