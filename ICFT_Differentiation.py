"""
July 2025 CSE 220 — Inverse CFT Property (Differentiation)

Problem:
Let x(t) = Square(t) + 0.5 * Triangle(t). Compute X(f) numerically.
Define Y(f) = (j 2π f) X(f). Using the inverse CFT, compute y(t).
Verify that y(t) ≈ d/dt x(t).

Tasks:
1) Compute X(f) using CFT (trapz only).
2) Form Y(f) = j2πf X(f).
3) Compute y(t) using ICFT.
4) Compare y(t) with numerical derivative of x(t).

Constraints:
• OOP only, no FFT/DFT.
• Use np.trapezoid() for integrals.
• t in [-5, 5] with >= 2000 samples, f in [-10, 10] with >= 1000 samples.
"""

import numpy as np
import matplotlib.pyplot as plt


class ContinuousSignal:
    def __init__(self, t):
        self.t = t

    def values(self):
        raise NotImplementedError("Subclasses must implement values().")


class SignalGenerator(ContinuousSignal):
    def square(self, amplitude, frequency):
        return amplitude * np.sign(np.sin(2 * np.pi * frequency * self.t))

    def triangle(self, amplitude, frequency):
        return (2 * amplitude / np.pi) * np.arcsin(np.sin(2 * np.pi * frequency * self.t))

    def rectangular(self, width):
        return np.where(np.abs(self.t) <= (width / 2), 1.0, 0.0)


class CompositeSignal(ContinuousSignal):
    def __init__(self, t):
        super().__init__(t)
        self.components = []

    def add_component(self, signal):
        self.components.append(signal)

    def values(self):
        if not self.components:
            return np.zeros_like(self.t)
        total = np.zeros_like(self.t, dtype=float)
        for comp in self.components:
            if hasattr(comp, "values"):
                total += comp.values()
            else:
                total += comp
        return total


class CFTAnalyzer:
    def __init__(self, t, frequencies):
        self.t = t
        self.frequencies = frequencies

    def compute_cft(self, x_t):
        real = np.zeros_like(self.frequencies, dtype=float)
        imag = np.zeros_like(self.frequencies, dtype=float)
        for i, f in enumerate(self.frequencies):
            cos_term = np.cos(2 * np.pi * f * self.t)
            sin_term = np.sin(2 * np.pi * f * self.t)
            real[i] = np.trapezoid(x_t * cos_term, self.t)
            imag[i] = -np.trapezoid(x_t * sin_term, self.t)
        return real, imag


class ICFTAnalyzer:
    def __init__(self, frequencies, t):
        self.frequencies = frequencies
        self.t = t

    def compute_icft(self, X_real, X_imag):
        x_real = np.zeros_like(self.t, dtype=float)
        x_imag = np.zeros_like(self.t, dtype=float)
        for i, ti in enumerate(self.t):
            cos_term = np.cos(2 * np.pi * self.frequencies * ti)
            sin_term = np.sin(2 * np.pi * self.frequencies * ti)
            x_real[i] = np.trapezoid(X_real * cos_term - X_imag * sin_term, self.frequencies)
            x_imag[i] = np.trapezoid(X_real * sin_term + X_imag * cos_term, self.frequencies)
        return x_real, x_imag


def main():
    t = np.linspace(-5, 5, 2500)
    f = np.linspace(-20, 20, 2000)
    dt = t[1] - t[0]

    gen = SignalGenerator(t)
    window = gen.rectangular(4.0)

    base = CompositeSignal(t)
    base.add_component(gen.square(1.0, 1.0) * window)
    base.add_component(gen.triangle(0.5, 1.0) * window)

    x_t = base.values()
    x_dt = np.gradient(x_t, dt)
    kernel = np.array([0.25, 0.5, 0.25])
    x_dt = np.convolve(x_dt, kernel, mode="same")

    cft = CFTAnalyzer(t, f)
    X_real, X_imag = cft.compute_cft(x_t)

    # Y(f) = j2π f X(f)
    Y_real = -2 * np.pi * f * X_imag
    Y_imag = 2 * np.pi * f * X_real

    icft = ICFTAnalyzer(f, t)
    y_real, y_imag = icft.compute_icft(Y_real, Y_imag)

    mse_real = np.mean((y_real - x_dt) ** 2)
    mse_imag = np.mean(y_imag ** 2)

    print(f"MSE real (vs derivative): {mse_real:.6e}")
    print(f"Imag energy: {mse_imag:.6e}")

    plt.figure(figsize=(10, 5))
    plt.plot(t, x_dt, label="d/dt x(t)")
    plt.plot(t, y_real, "--", label="ICFT result (real)")
    plt.xlabel("Time (t)")
    plt.ylabel("Amplitude")
    plt.title("ICFT Differentiation Verification")
    plt.grid(True)
    plt.legend()

    plt.show()


if __name__ == "__main__":
    main()
