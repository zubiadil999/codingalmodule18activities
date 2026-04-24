def gradient_descent():
    # 1. Initialization
    current_x = 10  # Shuruati point (Random start)
    learning_rate = 0.1  # Kitna bada step lena hai (Alpha)
    iterations = 50  # Kitni baar loop chalana hai

    # 2. Optimization Loop
    print(f"Starting at x = {current_x}")
    print("-" * 30)

    for i in range(iterations):
        # Slope (Gradient) of y = x^2 is 2*x
        slope = 2 * current_x

        # Update current_x: x_new = x_old - (learning_rate * slope)
        current_x = current_x - (learning_rate * slope)

        # Har step ke baad value print karna (Har 5th step)
        if i % 5 == 0:
            print(f"Iteration {i+1}: x = {current_x:.4f}")

    print("-" * 30)
    print(f"Final Minimum Point: x ≈ {round(current_x)}")


# Function call
gradient_descent()
