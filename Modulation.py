"""
July 2025 CSE 220 — Similar Practice Problem (Modulation Property of CFT)

Problem:
Let
    x(t) = Square(t) + 0.5 * Triangle(t)
Define modulation by f0 = 3:
    y(t) = x(t) cos(2π f0 t)

Tasks:
1) Compute X(f) and Y(f) numerically using trapezoidal integration only.
2) Verify modulation property:
       y(t) = x(t) cos(2π f0 t)  <=>
       Y(f) = 0.5 [X(f - f0) + X(f + f0)]
3) Plot |Y(f)| vs |0.5(X(f-f0)+X(f+f0))| and their phases.
4) Compute MSE for magnitude and phase.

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


def magnitude_phase(real, imag):
    mag = np.sqrt(real**2 + imag**2)
    phase = np.arctan2(imag, real)
    return mag, phase


def wrap_phase(phi):
    return (phi + np.pi) % (2 * np.pi) - np.pi


def main():
    f0 = 3.0

    t = np.linspace(-5, 5, 2500)
    f = np.linspace(-10, 10, 1500)

    gen = SignalGenerator(t)
    window = gen.rectangular(4.0)

    base = CompositeSignal(t)
    base.add_component(gen.square(1.0, 1.0) * window)
    base.add_component(gen.triangle(0.5, 1.0) * window)

    x_t = base.values()
    y_t = x_t * np.cos(2 * np.pi * f0 * t)

    cft = CFTAnalyzer(t, f)
    X_real, X_imag = cft.compute_cft(x_t)
    Y_real, Y_imag = cft.compute_cft(y_t)

    # Predicted Y(f) = 0.5 [X(f-f0) + X(f+f0)]
    X_real_m = np.interp(f - f0, f, X_real, left=0.0, right=0.0)
    X_imag_m = np.interp(f - f0, f, X_imag, left=0.0, right=0.0)
    X_real_p = np.interp(f + f0, f, X_real, left=0.0, right=0.0)
    X_imag_p = np.interp(f + f0, f, X_imag, left=0.0, right=0.0)

    Yp_real = 0.5 * (X_real_m + X_real_p)
    Yp_imag = 0.5 * (X_imag_m + X_imag_p)

    Y_mag, Y_phase = magnitude_phase(Y_real, Y_imag)
    Yp_mag, Yp_phase = magnitude_phase(Yp_real, Yp_imag)

    mse_mag = np.mean((Y_mag - Yp_mag) ** 2)
    phase_err = wrap_phase(Y_phase - Yp_phase)
    mse_phase = np.mean(phase_err ** 2)

    print(f"MSE magnitude: {mse_mag:.6e}")
    print(f"MSE phase:     {mse_phase:.6e}")

    plt.figure(figsize=(10, 5))
    plt.plot(f, Y_mag, label=r"$|Y(f)|$")
    plt.plot(f, Yp_mag, "--", label=r"$|0.5(X(f-f_0)+X(f+f_0))|$")
    plt.xlabel("Frequency (f)")
    plt.ylabel("Magnitude")
    plt.title("Modulation Verification: Magnitude")
    plt.grid(True)
    plt.legend()

    plt.figure(figsize=(10, 5))
    plt.plot(f, Y_phase, label=r"$\angle Y(f)$")
    plt.plot(f, Yp_phase, "--", label=r"$\angle (0.5(X_{-}+X_{+}))$")
    plt.xlabel("Frequency (f)")
    plt.ylabel("Phase (rad)")
    plt.title("Modulation Verification: Phase")
    plt.grid(True)
    plt.legend()

    plt.show()


if __name__ == "__main__":
    main()
