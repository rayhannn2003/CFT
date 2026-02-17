import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# Abstract Base Class
# =====================================================
class ContinuousSignal:
    def __init__(self, t):
        self.t = t

    def values(self):
        raise NotImplementedError("Subclasses must implement values().")


# =====================================================
# Signal Generator
# =====================================================
class SignalGenerator(ContinuousSignal):
    def square(self, amplitude, frequency):
        return amplitude * np.sign(np.sin(2 * np.pi * frequency * self.t))

    def triangle(self, amplitude, frequency):
        return (2 * amplitude / np.pi) * np.arcsin(np.sin(2 * np.pi * frequency * self.t))


# =====================================================
# Composite Signal
# =====================================================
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
        for component in self.components:
            if hasattr(component, "values"):
                total = total + component.values()
            else:
                total = total + component
        return total


# =====================================================
# Time Shift Modifier
# =====================================================
class TimeShiftModifier(ContinuousSignal):
    """
    y(t) = x(t - t0)
    """
    def __init__(self, base_signal: ContinuousSignal, t, t0):
        super().__init__(t)
        self.base_signal = base_signal
        self.t0 = t0

    def values(self):
        # Evaluate x(t - t0) from sampled x(t) using interpolation
        return np.interp(
            self.t - self.t0,
            self.base_signal.t,
            self.base_signal.values(),
            left=0.0,
            right=0.0
        )


# =====================================================
# CFT Analyzer (real/imag split, trapezoid integration)
# =====================================================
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


# =====================================================
# Helpers
# =====================================================
def magnitude_phase(real, imag):
    mag = np.sqrt(real**2 + imag**2)
    phase = np.arctan2(imag, real)
    return mag, phase

def wrap_phase(phi):
    return (phi + np.pi) % (2 * np.pi) - np.pi


# =====================================================
# Main
# =====================================================
def main():
    # Given
    t0 = 0.8

    # Axes
    t = np.linspace(-5, 5, 2500)      # >= 2000 samples
    f = np.linspace(-10, 10, 1500)    # >= 1000 samples

    # x(t) = Square(t) + 0.5 Triangle(t)
    gen = SignalGenerator(t)
    x_signal = CompositeSignal(t)
    x_signal.add_component(gen.square(1.0, 1.0))
    x_signal.add_component(gen.triangle(0.5, 1.0))

    x_t = x_signal.values()

    # y(t) = x(t - t0)
    shifter = TimeShiftModifier(x_signal, t, t0)
    y_t = shifter.values()

    # CFTs
    cft = CFTAnalyzer(t, f)
    X_real, X_imag = cft.compute_cft(x_t)
    Y_real, Y_imag = cft.compute_cft(y_t)

    # Measured mag/phase
    X_mag, X_phase = magnitude_phase(X_real, X_imag)
    Y_mag, Y_phase = magnitude_phase(Y_real, Y_imag)

    # Predicted phase by time-shift property:
    # Y(f) = X(f) * exp(-j2πft0)
    # => angle Y = angle X - 2πft0
    Y_phase_pred = wrap_phase(X_phase - 2 * np.pi * f * t0)

    # MSE
    mse_mag = np.mean((Y_mag - X_mag) ** 2)
    phase_err = wrap_phase(Y_phase - Y_phase_pred)
    mse_phase = np.mean(phase_err ** 2)

    print(f"MSE magnitude: {mse_mag:.6e}")
    print(f"MSE phase:     {mse_phase:.6e}")

    # Plot magnitude verification: |Y(f)| vs |X(f)|
    plt.figure(figsize=(10, 5))
    plt.plot(f, Y_mag, label=r"$|Y(f)|$")
    plt.plot(f, X_mag, "--", label=r"$|X(f)|$")
    plt.xlabel("Frequency (f)")
    plt.ylabel("Magnitude")
    plt.title("Time Shift Verification: Magnitude")
    plt.grid(True)
    plt.legend()

    # Plot phase verification: angle Y(f) vs angle X(f)-2πft0
    plt.figure(figsize=(10, 5))
    plt.plot(f, Y_phase, label=r"$\angle Y(f)$")
    plt.plot(f, Y_phase_pred, "--", label=r"$\angle X(f)-2\pi f t_0$")
    plt.xlabel("Frequency (f)")
    plt.ylabel("Phase (rad)")
    plt.title("Time Shift Verification: Phase")
    plt.grid(True)
    plt.legend()

    plt.show()


if __name__ == "__main__":
    main()