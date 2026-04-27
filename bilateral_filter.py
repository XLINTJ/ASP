import numpy as np

def bilateral_filter_1d(signal, diameter=5, sigma_spatial=2.0, sigma_intensity=0.1):

    assert diameter % 2 == 1,
    half = diameter // 2
    length = len(signal)
    filtered = np.zeros_like(signal)

    
    spatial_weights = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma_spatial) ** 2)

    for i in range(length):
        left = max(i - half, 0)
        right = min(i + half + 1, length)
        window = signal[left:right]
        intensity_weights = np.exp(-0.5 * ((window - signal[i]) / sigma_intensity) ** 2)
        spatial_slice = spatial_weights[(left - (i - half)):(right - (i - half))]
        weights = spatial_slice * intensity_weights
        filtered[i] = np.sum(weights * window) / np.sum(weights)

    return filtered


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    
    x = np.linspace(0, 4 * np.pi, 200)
    signal = np.sin(x) + 0.3 * np.random.randn(200)
    signal[50] += 3 
    signal[150] -= 2 

    filtered_signal = bilateral_filter_1d(signal, diameter=3, sigma_spatial=3, sigma_intensity=0.3)

    plt.plot(signal, label='Original Signal')
    plt.plot(filtered_signal, label='Bilateral Filtered')
    plt.legend()
    plt.title('1D Bilateral Filter')
    plt.show()

