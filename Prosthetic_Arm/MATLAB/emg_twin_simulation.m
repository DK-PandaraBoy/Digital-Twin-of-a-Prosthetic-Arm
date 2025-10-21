%% Digital Twin Simulation of EMG Signal Processing
clear; close all; clc;

% --- 1. Simulate EMG-like signal ---
fs = 1000;          % Sampling frequency (Hz)
t = 0:1/fs:5;       % 5 seconds
emg = 0.5*sin(2*pi*50*t) + 0.3*randn(size(t));  % Simulated EMG + noise

% --- 2. Compute classical EMG features ---
window = 100;  % samples per window (~100 ms)
MAV = movmean(abs(emg), window);
RMS = sqrt(movmean(emg.^2, window));

% --- 3. Plot signals and features ---
figure;
subplot(3,1,1);
plot(t, emg), title('Raw EMG Signal'), ylabel('Amplitude (V)');

subplot(3,1,2);
plot(t, MAV, 'r'), title('Mean Absolute Value (MAV)');

subplot(3,1,3);
plot(t, RMS, 'g'), title('Root Mean Square (RMS)'), xlabel('Time (s)');

% --- 4. Noise robustness test ---
snr_values = 0:5:30;  % Signal-to-noise ratios
rms_means = zeros(size(snr_values));

for i = 1:length(snr_values)
    noisy_emg = awgn(emg, snr_values(i), 'measured');
    rms_means(i) = mean(sqrt(movmean(noisy_emg.^2, window)));
end

figure;
plot(snr_values, rms_means, 'bo-');
title('RMS feature under different SNR levels');
xlabel('SNR (dB)'); ylabel('Mean RMS Value');

disp("✅ Digital Twin simulation running!");

% --- 5. Intent classification demo (LDA simulation) ---
% Two gestures: Rest (0) vs Active (1)
labels = double(RMS > mean(RMS) + 0.1);  

figure;
plot(t, labels, 'LineWidth', 2);
title('Simulated Intent Prediction (Binary Class)');
xlabel('Time (s)');
ylabel('Intent Class');
ylim([-0.2 1.2]);
