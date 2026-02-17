"""
July 2025 CSE 220 — Similar Practice Problem (Conjugation Property of CFT)

Problem:
Let x(t) be a complex-valued signal defined by modulating a real base signal:
    x(t) = s(t) * e^{j2\\pi f0 t}
where s(t) = Square(t) + 0.5 * Triangle(t), and f0 = 3.

Define:
    y(t) = x*(t)  (complex conjugate in time)

Tasks:
1) Compute X(f) and Y(f) numerically using trapezoidal integration only.
2) Verify conjugation property:
       y(t) = x*(t)  <=>  Y(f) = X*(-f)
3) Plot |Y(f)| vs |X(-f)| and their phases.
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


class ModulatedSignal(ContinuousSignal):
    """x(t) = s(t) e^{j2π f0 t}, returned as real/imag parts."""

    def __init__(self, base_signal: ContinuousSignal, t, f0: float):
        super().__init__(t)
        self.base_signal = base_signal
        self.f0 = f0

    def values(self):
        return self.base_signal.values()

    def real_imag(self):
        s_t = self.base_signal.values()
        cos_term = np.cos(2 * np.pi * self.f0 * self.t)
        sin_term = np.sin(2 * np.pi * self.f0 * self.t)
        return s_t * cos_term, s_t * sin_term


class CFTAnalyzer:
    def __init__(self, t, frequencies):
        self.t = t
        self.frequencies = frequencies

    def compute_cft_real(self, x_t):
        real = np.zeros_like(self.frequencies, dtype=float)
        imag = np.zeros_like(self.frequencies, dtype=float)
        for i, f in enumerate(self.frequencies):
            cos_term = np.cos(2 * np.pi * f * self.t)
            sin_term = np.sin(2 * np.pi * f * self.t)
            real[i] = np.trapezoid(x_t * cos_term, self.t)
            imag[i] = -np.trapezoid(x_t * sin_term, self.t)
        return real, imag

    def compute_cft_complex(self, x_real, x_imag):
        real = np.zeros_like(self.frequencies, dtype=float)
        imag = np.zeros_like(self.frequencies, dtype=float)
        for i, f in enumerate(self.frequencies):
            cos_term = np.cos(2 * np.pi * f * self.t)
            sin_term = np.sin(2 * np.pi * f * self.t)
            real[i] = np.trapezoid(x_real * cos_term + x_imag * sin_term, self.t)
            imag[i] = np.trapezoid(x_imag * cos_term - x_real * sin_term, self.t)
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
    base = CompositeSignal(t)
    base.add_component(gen.square(1.0, 1.0))
    base.add_component(gen.triangle(0.5, 1.0))

    mod = ModulatedSignal(base, t, f0=f0)
    x_real, x_imag = mod.real_imag()

    # y(t) = x*(t) => conjugate: real stays, imag flips sign
    y_real = x_real
    y_imag = -x_imag

    cft = CFTAnalyzer(t, f)
    X_real, X_imag = cft.compute_cft_complex(x_real, x_imag)
    Y_real, Y_imag = cft.compute_cft_complex(y_real, y_imag)

    # Predicted: Y(f) = X*(-f)
    f_mapped = -f
    Xr_m = np.interp(f_mapped, f, X_real, left=0.0, right=0.0)
    Xi_m = np.interp(f_mapped, f, X_imag, left=0.0, right=0.0)
    Yp_real = Xr_m
    Yp_imag = -Xi_m

    Y_mag, Y_phase = magnitude_phase(Y_real, Y_imag)
    Yp_mag, Yp_phase = magnitude_phase(Yp_real, Yp_imag)

    mse_mag = np.mean((Y_mag - Yp_mag) ** 2)
    phase_err = wrap_phase(Y_phase - Yp_phase)
    mse_phase = np.mean(phase_err ** 2)

    print(f"MSE magnitude: {mse_mag:.6e}")
    print(f"MSE phase:     {mse_phase:.6e}")

    plt.figure(figsize=(10, 5))
    plt.plot(f, Y_mag, label=r"$|Y(f)|$")
    plt.plot(f, Yp_mag, "--", label=r"$|X(-f)|$")
    plt.xlabel("Frequency (f)")
    plt.ylabel("Magnitude")
    plt.title("Conjugation Verification: Magnitude")
    plt.grid(True)
    plt.legend()

    plt.figure(figsize=(10, 5))
    plt.plot(f, Y_phase, label=r"$\angle Y(f)$")
    plt.plot(f, Yp_phase, "--", label=r"$\angle X(-f)$")
    plt.xlabel("Frequency (f)")
    plt.ylabel("Phase (rad)")
    plt.title("Conjugation Verification: Phase")
    plt.grid(True)
    plt.legend()

    plt.show()


if __name__ == "__main__":
    main()
