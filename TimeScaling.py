"""
July 2025 CSE 220 — Similar Practice Problem (Time Scaling Property of CFT)

Problem:
Consider the signal
    x(t) = Square(t) + 0.5 * Triangle(t)

Let a = 2.5 and define:
    y(t) = x(a t)

Tasks:
1) Compute the CFT X(f) and Y(f) numerically using trapezoidal integration only.
2) Verify the time-scaling property:
       y(t) = x(a t)  <=>  Y(f) = (1/|a|) X(f/a)
3) Numerical verification plots:
   • Plot |Y(f)| and (1/|a|) |X(f/a)|
   • Plot ∠Y(f) and ∠X(f/a)
4) Error analysis:
   • MSE_mag = (1/N) * sum_k (|Y(f_k)| - (1/|a|)|X(f_k/a)|)^2
   • MSE_phase = (1/N) * sum_k (wrap(∠Y(f_k) - ∠X(f_k/a)))^2

Constraints:
• Use OOP only, no FFT/DFT.
• Use np.trapezoid() for integrals.
• Use t in [-5, 5] with >= 2000 samples.
• Use f in [-10, 10] with >= 1000 samples.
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


class TimeScalingModifier(ContinuousSignal):
    """y(t) = x(a t) implemented by interpolation on the sampled grid."""

    def __init__(self, base_signal: ContinuousSignal, t, a: float):
        super().__init__(t)
        self.base_signal = base_signal
        self.a = a

    def values(self):
        return np.interp(
            self.a * self.t,
            self.base_signal.t,
            self.base_signal.values(),
            left=0.0,
            right=0.0,
        )


class CFTAnalyzer:
    """Numerical CFT using trapezoidal integration with real/imag split."""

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


def magnitude_phase(real, imag):
    mag = np.sqrt(real**2 + imag**2)
    phase = np.arctan2(imag, real)
    return mag, phase


def wrap_phase(phi):
    return (phi + np.pi) % (2 * np.pi) - np.pi


def main():
    a = 2.5

    # Axes
    t = np.linspace(-5, 5, 2500)
    f = np.linspace(-10, 10, 1500)

    # x(t) = Square(t) + 0.5 * Triangle(t)
    gen = SignalGenerator(t)
    x_signal = CompositeSignal(t)
    x_signal.add_component(gen.square(1.0, 1.0))
    x_signal.add_component(gen.triangle(0.5, 1.0))

    x_t = x_signal.values()

    # y(t) = x(a t)
    scaler = TimeScalingModifier(x_signal, t, a=a)
    y_t = scaler.values()

    # CFTs
    cft = CFTAnalyzer(t, f)
    X_real, X_imag = cft.compute_cft(x_t)
    Y_real, Y_imag = cft.compute_cft(y_t)

    # Predicted Y(f) = (1/|a|) X(f/a)
    f_mapped = f / a
    X_real_mapped = np.interp(f_mapped, f, X_real, left=0.0, right=0.0)
    X_imag_mapped = np.interp(f_mapped, f, X_imag, left=0.0, right=0.0)

    X_real_pred = (1.0 / abs(a)) * X_real_mapped
    X_imag_pred = (1.0 / abs(a)) * X_imag_mapped

    Y_mag, Y_phase = magnitude_phase(Y_real, Y_imag)
    X_mag, X_phase = magnitude_phase(X_real_pred, X_imag_pred)

    mse_mag = np.mean((Y_mag - X_mag) ** 2)
    phase_err = wrap_phase(Y_phase - X_phase)
    mse_phase = np.mean(phase_err ** 2)

    print(f"MSE magnitude: {mse_mag:.6e}")
    print(f"MSE phase:     {mse_phase:.6e}")

    # Plots
    plt.figure(figsize=(10, 5))
    plt.plot(f, Y_mag, label=r"$|Y(f)|$")
    plt.plot(f, X_mag, "--", label=r"$\frac{1}{|a|}|X(f/a)|$")
    plt.xlabel("Frequency (f)")
    plt.ylabel("Magnitude")
    plt.title("Time Scaling Verification: Magnitude")
    plt.grid(True)
    plt.legend()

    plt.figure(figsize=(10, 5))
    plt.plot(f, Y_phase, label=r"$\angle Y(f)$")
    plt.plot(f, X_phase, "--", label=r"$\angle X(f/a)$")
    plt.xlabel("Frequency (f)")
    plt.ylabel("Phase (rad)")
    plt.title("Time Scaling Verification: Phase")
    plt.grid(True)
    plt.legend()

    plt.show()


if __name__ == "__main__":
    main()
