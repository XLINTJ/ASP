import numpy as np
from sklearn.cluster import KMeans
import pandas as pd
import scipy
from scipy import stats
import scipy.signal as signal
from scipy.stats import wasserstein_distance
import scipy.special
import bilateral_filter_1 as bf
from scipy.special import comb
from numpy import linalg as LA
import bisect
import sys
import matplotlib.pyplot as plt

# from sw_fake_user_privacy_amplication_calc import calc_amplified_eps
from asp_privacy_amplication_calc import calc_amplified_eps
from dataset_process import dataset_process
from alg_and_measure import rangequery_diff,quantiles_diff
import csv


def gaussian_kernel(x):
    return (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x**2)

def sw(ori_samples, l, h, k, b_sw, randomized_bins=1024, domain_bins=1024):
    # ee = np.exp(eps)
    # w = ((eps * ee) - ee + 1) / (2 * ee * (ee - 1 - eps)) * 2
    # w = 2 * b
    # p = ee / (w * ee + 1)
    # q = 1 / (w * ee + 1)
    # q = 1 - w * p

    # b_sw = ((k * np.log(k)) - k + 1) / (2 * k * (k - 1 - np.log(k)))
    # print("b_sw", b_sw)
    w = 2 * b_sw
    p = k / (2 * b_sw * k + 1)
    q = 1 / (2 * b_sw * k + 1)
    # print("p", p)
    # print("b", b_sw)



    samples = (ori_samples - l) / (h - l)
    np.random.shuffle(samples)
    randoms = np.random.uniform(0, 1, len(samples))

    noisy_samples = np.zeros_like(samples)

    # baseline attack
    # if np.size(target_value) != 0:
    #     print("baseline attack")
    #     samples[:fake_user_num] = 1

    # report
    index = randoms <= (q * samples)
    noisy_samples[index] = randoms[index] / q - w / 2
    index = randoms > (q * samples)
    noisy_samples[index] = (randoms[index] - q * samples[index]) / p + samples[index] - w / 2
    index = randoms > q * samples + p * w
    noisy_samples[index] = (randoms[index] - q * samples[index] - p * w) / q + samples[index] + w / 2

    # report matrix
    m = randomized_bins
    n = domain_bins
    m_cell = (1 + w) / m
    n_cell = 1 / n

    transform = np.ones((m, n)) * q * m_cell
    for i in range(n):
        left_most_v = (i * n_cell)
        right_most_v = ((i + 1) * n_cell)

        ll_bound = int(left_most_v / m_cell)
        lr_bound = int((left_most_v + w) / m_cell)
        rl_bound = int(right_most_v / m_cell)
        rr_bound = int((right_most_v + w) / m_cell)

        ll_v = left_most_v - w / 2
        rl_v = right_most_v - w / 2
        l_p = ((ll_bound + 1) * m_cell - w / 2 - ll_v) * (p - q) + q * m_cell
        r_p = ((rl_bound + 1) * m_cell - w / 2 - rl_v) * (p - q) + q * m_cell
        if rl_bound > ll_bound:
            transform[ll_bound, i] = (l_p - q * m_cell) * (
                        (ll_bound + 1) * m_cell - w / 2 - ll_v) / n_cell * 0.5 + q * m_cell
            transform[ll_bound + 1, i] = p * m_cell - (p * m_cell - r_p) * (
                        rl_v - ((ll_bound + 1) * m_cell - w / 2)) / n_cell * 0.5
        else:
            transform[ll_bound, i] = (l_p + r_p) / 2
            transform[ll_bound + 1, i] = p * m_cell

        lr_v = left_most_v + w / 2
        rr_v = right_most_v + w / 2
        r_p = (rr_v - (rr_bound * m_cell - w / 2)) * (p - q) + q * m_cell
        l_p = (lr_v - (lr_bound * m_cell - w / 2)) * (p - q) + q * m_cell
        if rr_bound > lr_bound:
            if rr_bound < m:
                transform[rr_bound, i] = (r_p - q * m_cell) * (
                            rr_v - (rr_bound * m_cell - w / 2)) / n_cell * 0.5 + q * m_cell

            transform[rr_bound - 1, i] = p * m_cell - (p * m_cell - l_p) * (
                        (rr_bound * m_cell - w / 2) - lr_v) / n_cell * 0.5

        else:
            transform[rr_bound, i] = (l_p + r_p) / 2
            transform[rr_bound - 1, i] = p * m_cell

        if rr_bound - 1 > ll_bound + 2:
            transform[ll_bound + 2: rr_bound - 1, i] = p * m_cell

    # min_p = np.min(transform)
    # mark = transform == min_p
    # transform[mark] = 0

    max_iteration = 10000
    loglikelihood_threshold = 1e-3
    ns_hist, _ = np.histogram(noisy_samples, bins=randomized_bins, range=(-w / 2, 1 + w / 2))

    # import matplotlib.pyplot as plt
    # bin_index = np.linspace(-w/2, 1+w/2, randomized_bins + 1)[1:] - 1 / (2 * randomized_bins)
    # plt.bar(bin_index, ns_hist / len(noisy_samples), width=(1+w) / randomized_bins)
    # plt.show()

    # return EM(n, ns_hist, transform, max_iteration, loglikelihood_threshold) * len(noisy_samples), EMS(n, ns_hist, transform, max_iteration, loglikelihood_threshold) * len(noisy_samples)
    # return EMS(n, ns_hist, transform, max_iteration, loglikelihood_threshold) * len(noisy_samples)
    # return EMS_first_diff(n, ns_hist, transform, max_iteration, loglikelihood_threshold) * len(noisy_samples)
    return EMAS(n, ns_hist, transform, max_iteration, loglikelihood_threshold) * len(noisy_samples)


def EM(n, ns_hist, transform, max_iteration, loglikelihood_threshold):
    theta = np.ones(n) / float(n)

    theta_old = np.zeros(n)
    r = 0
    sample_size = sum(ns_hist)
    # print("sample size", sample_size)
    old_logliklihood = 0

    while (LA.norm(theta_old - theta, ord=1) > 1 / sample_size) and (r < max_iteration):
    # while (LA.norm(theta_old - theta, ord=1) > 1 / sample_size) or (r < max_iteration):
    # while r < max_iteration:
    #     print("theta", theta)
        theta_old = np.copy(theta)
        X_condition = np.matmul(transform, theta_old)
        # print("X_condition:", X_condition)
        TMP = transform.T / X_condition
        # print("TMP:", TMP[3])

        P = np.copy(np.matmul(TMP, ns_hist))
        # print("P:", P)
        P = P * theta_old

        theta = np.copy(P / sum(P))
        # print("hist:", ns_hist)
        # print("theta:", theta)

        # logliklihood = np.inner(ns_hist, np.log(np.matmul(transform, theta)))
        # imporve = logliklihood - old_logliklihood

        # if r > 1 and abs(imporve) < loglikelihood_threshold:
        #     print("stop when", imporve, loglikelihood_threshold)
        #     break

        # old_logliklihood = logliklihood
        # print("logliklihood", logliklihood)
        # print("r", r)
        r += 1
        # print("running time each iter", end_time - begin_time)
    return theta

def EMS(n, ns_hist, transform, max_iteration, loglikelihood_threshold):
    # smoothing matrix
    smoothing_factor = 2
    binomial_tmp = [scipy.special.binom(smoothing_factor, k) for k in range(smoothing_factor + 1)]
    smoothing_matrix = np.zeros((n, n))
    central_idx = int(len(binomial_tmp) / 2)
    for i in range(int(smoothing_factor / 2)):
        smoothing_matrix[i, : central_idx + i + 1] = binomial_tmp[central_idx - i:]
    for i in range(int(smoothing_factor / 2), n - int(smoothing_factor / 2)):
        smoothing_matrix[i, i - central_idx: i + central_idx + 1] = binomial_tmp
    for i in range(n - int(smoothing_factor / 2), n):
        remain = n - i - 1
        smoothing_matrix[i, i - central_idx + 1:] = binomial_tmp[: central_idx + remain]
    row_sum = np.sum(smoothing_matrix, axis=1)
    smoothing_matrix = (smoothing_matrix.T / row_sum).T

    smoothing_matrix[-1, -1] = 2/3
    smoothing_matrix[-1, -2] = 1/3
    # print("smoothing_matrix", smoothing_matrix)

    # EMS
    theta = np.ones(n) / float(n)
    theta_old = np.zeros(n)
    r = 0
    sample_size = sum(ns_hist)
    old_logliklihood = 0

    # while LA.norm(theta_old - theta, ord=1) > 1 / sample_size and r < max_iteration:
    # while r < max_iteration:
    while (LA.norm(theta_old - theta, ord=1) > 1 / sample_size) and (r < max_iteration):
        theta_old = np.copy(theta)
        X_condition = np.matmul(transform, theta_old)

        TMP = transform.T / X_condition

        P = np.copy(np.matmul(TMP, ns_hist))
        P = P * theta_old

        theta = np.copy(P / sum(P))

        theta = np.matmul(smoothing_matrix, theta)
        theta = theta / sum(theta)



        # Calibrate
        # sample_size = int(np.sum(ns_hist))
        # fake_user_freq_per_bin = int(sample_size * fake_user_times / (fake_user_times + 1)) / sample_size / n
        # true_report_num = int(sample_size * 1 / (fake_user_times + 1))
        # theta = (theta - fake_user_freq_per_bin) * sample_size
        # while (np.fabs(sum(theta) - true_report_num) > 1) or (theta < 0).any():  # Norm-Sub
        #     theta[theta < 0] = 0
        #     total = sum(theta)
        #     mask = theta > 0
        #     diff = (true_report_num - total) / sum(mask)
        #     # weight = 1/theta[mask] / np.sum(1/theta[mask])
        #     weight = 1
        #     theta[mask] += diff * weight
        # theta = theta / sample_size
        # theta = np.matmul(smoothing_matrix, theta)
        # theta = theta + fake_user_freq_per_bin


        logliklihood = np.inner(ns_hist, np.log(np.matmul(transform, theta)))
        imporve = logliklihood - old_logliklihood

        # if r > 1 and abs(imporve) < loglikelihood_threshold:
            # print("stop when", imporve / old_logliklihood, loglikelihood_threshold)
            # break

        old_logliklihood = logliklihood

        r += 1
    return theta

def EMS_first_diff(n, ns_hist, transform, max_iteration, loglikelihood_threshold):
    # smoothing matrix
    smoothing_factor = 2
    binomial_tmp = [scipy.special.binom(smoothing_factor, k) for k in range(smoothing_factor + 1)]
    smoothing_matrix = np.zeros((n, n))
    central_idx = int(len(binomial_tmp) / 2)
    for i in range(int(smoothing_factor / 2)):
        smoothing_matrix[i, : central_idx + i + 1] = binomial_tmp[central_idx - i:]
    for i in range(int(smoothing_factor / 2), n - int(smoothing_factor / 2)):
        smoothing_matrix[i, i - central_idx: i + central_idx + 1] = binomial_tmp
    for i in range(n - int(smoothing_factor / 2), n):
        remain = n - i - 1
        smoothing_matrix[i, i - central_idx + 1:] = binomial_tmp[: central_idx + remain]
    row_sum = np.sum(smoothing_matrix, axis=1)
    smoothing_matrix = (smoothing_matrix.T / row_sum).T

    smoothing_matrix[-1, -1] = 2/3
    smoothing_matrix[-1, -2] = 1/3
    # print("smoothing_matrix", smoothing_matrix)

    # EMS
    theta = np.ones(n) / float(n)
    theta_old = np.zeros(n)
    r = 0
    sample_size = sum(ns_hist)
    old_logliklihood = 0

    tau = np.zeros(n)
    for j in range(n):
        temp = 0
        for i in range(n):
            temp += n ** 2 * transform[i, j] / np.sum(transform[i, :]) ** 2
        tau[j] = 1 / temp
    tau = np.mean(tau)

    # while LA.norm(theta_old - theta, ord=1) > 1 / sample_size and r < max_iteration:
    # while r < max_iteration:
    while (LA.norm(theta_old - theta, ord=1) > 1 / sample_size) and (r < max_iteration):
        theta_old = np.copy(theta)
        X_condition = np.matmul(transform, theta_old)

        TMP = transform.T / X_condition

        P = np.copy(np.matmul(TMP, ns_hist))
        P = P * theta_old

        theta = np.copy(P / sum(P))

        #----------------------------------------------------------------------------------------
        # first_diff = theta[1:] - theta[:-1]  # first difference
        # first_diff = first_diff[1:] - first_diff[:-1]
        # print("first diff", first_diff)
        # first_diff = np.array([[np.fabs(x)] for x in first_diff])
        # first_diff_splited = np.array_split(first_diff, 128)


        # for i in range(128):
        #     kmeans = KMeans(n_clusters=2, random_state=0, n_init="auto").fit(first_diff_splited[i])
        #     label = np.append(label, kmeans.labels_)
        # print(label)
        # ----------------------------------------------------------------------------------------

        # Smoothing step
        label_old = np.zeros(n)


        if r > 9000:
            first_diff = theta[1:] - theta[:-1]  # first difference
            first_diff = np.array([[np.fabs(x)] for x in first_diff])
            label = np.array([0])
            kmeans = KMeans(n_clusters=2, random_state=0, n_init="auto").fit(first_diff)  # 0 is small-error cluster, 1 is large-error cluster
            label = np.append(label, kmeans.labels_)
            label = np.logical_or(label_old, label)
            label_old = label
            # last_theta = np.copy(theta)
            frozen_theta = theta[label]
            # print(frozen_theta)
            # theta = np.matmul(smoothing_matrix, theta)
            # theta[label] = frozen_theta
            # theta = theta / sum(theta)

            T = 1.5 * np.sqrt(tau)

            # rkde = stats.gaussian_kde(resamples)
            # kde_estimator = rkde.pdf(value) / np.sum(rkde.pdf(value))
            # print(rkde.pdf(value) / np.sum(rkde.pdf(value)))

            temp = np.zeros(n)
            idx_l = bisect.bisect_left(np.cumsum(theta), T)
            if idx_l >= int(n * 0.05):
                # idx_l = int(n * 0.05)
                # theta[:idx_l] = kde_estimator[:idx_l]
                temp[:idx_l] = signal.medfilt(theta[:idx_l], 7)

            idx_r = bisect.bisect_left(np.cumsum(theta[::-1]), T)
            if idx_r >= int(n * 0.05):
                # idx_r = int(n * 0.05)
                # theta[-idx_r:] = kde_estimator[-idx_r:]
                temp[-idx_r:] = signal.medfilt(theta[-idx_r:], 7)

            # mark = temp > 0
            # theta[mark] = temp[mark]
            # theta[idx_l:-idx_r] = np.matmul(smoothing_matrix[idx_l:-idx_r, idx_l:-idx_r], theta[idx_l:-idx_r])

            if idx_l >= int(n * 0.05) or idx_r >= int(n * 0.05):
                mark = temp > 0
                theta[mark] = temp[mark]
                theta[idx_l:-idx_r] = np.matmul(smoothing_matrix[idx_l:-idx_r, idx_l:-idx_r], theta[idx_l:-idx_r])
            else:
                theta = np.matmul(smoothing_matrix, theta)
            theta[label] = frozen_theta
            theta = theta / sum(theta)



        logliklihood = np.inner(ns_hist, np.log(np.matmul(transform, theta)))
        imporve = logliklihood - old_logliklihood

        # if r > 1 and abs(imporve) < loglikelihood_threshold:
            # print("stop when", imporve / old_logliklihood, loglikelihood_threshold)
            # break

        old_logliklihood = logliklihood

        r += 1
    return theta

def EMAS(n, ns_hist, transform, max_iteration, loglikelihood_threshold):
    # smoothing matrix
    smoothing_factor = 2
    binomial_tmp = [scipy.special.binom(smoothing_factor, k) for k in range(smoothing_factor + 1)]
    smoothing_matrix = np.zeros((n, n))
    central_idx = int(len(binomial_tmp) / 2)
    for i in range(int(smoothing_factor / 2)):
        smoothing_matrix[i, : central_idx + i + 1] = binomial_tmp[central_idx - i:]
    for i in range(int(smoothing_factor / 2), n - int(smoothing_factor / 2)):
        smoothing_matrix[i, i - central_idx: i + central_idx + 1] = binomial_tmp
    for i in range(n - int(smoothing_factor / 2), n):
        remain = n - i - 1
        smoothing_matrix[i, i - central_idx + 1:] = binomial_tmp[: central_idx + remain]
    row_sum = np.sum(smoothing_matrix, axis=1)
    smoothing_matrix = (smoothing_matrix.T / row_sum).T

    smoothing_matrix[-1, -1] = 2/3
    smoothing_matrix[-1, -2] = 1/3
    standard_smoothing_matrix = np.copy(smoothing_matrix)
    # print("smoothing_matrix", smoothing_matrix)

    # EMS
    theta = np.ones(n) / float(n)
    theta_old = np.zeros(n)
    theta_last_round = np.zeros(n)
    smoothness_last_round = 0
    r = 0
    sample_size = sum(ns_hist)
    old_logliklihood = 0


    # tau = np.zeros(n)
    # for j in range(n):
    #     temp = 0
    #     for i in range(n):
    #         temp += n ** 2 * transform[i, j] / np.sum(transform[i, :]) ** 2
    #     tau[j] = 1 / temp
    # tau = np.mean(tau)

    temp = 0
    for j in range(n):
        temp += ns_hist[j] * n ** 2 * transform[0, j] / np.sum(transform[0, :]) ** 2
    temp = temp / np.sum(ns_hist)
    tau = 1 / temp
    sigma = np.sqrt(tau)
    # if eps > 0.5:
    #     sigma = np.sqrt(100 * tau)
    # else:
    #     sigma = np.sqrt(10 * tau)
    weight = np.zeros(n)
    label_old = np.zeros(n)
    sigma_spatial = 1
    # while LA.norm(theta_old - theta, ord=1) > 1 / sample_size and r < max_iteration:
    # while r < max_iteration:
    while (LA.norm(theta_old - theta, ord=1) > 1 / (sample_size)) and (r < max_iteration):
        theta_old = np.copy(theta)
        X_condition = np.matmul(transform, theta_old)

        TMP = transform.T / X_condition

        P = np.copy(np.matmul(TMP, ns_hist))
        P = P * theta_old

        theta = np.copy(P / sum(P))

        # weight = np.fabs(theta - theta_old)
        # diff_1 = np.append([0], np.diff(theta))
        # diff_2 = np.append([0], np.diff(theta[::-1]))
        # k = 0.5
        # weight_1 = np.exp(-diff_1 ** 2 / k ** 2)
        # weight_2 = np.exp(-diff_2 ** 2 / k ** 2)
        # weight = weight_1 + weight_2
        # standard_smoothing_matrix[standard_smoothing_matrix > 0] = 1/3
        # for i in range(1, n-2):
        #     # smoothing_matrix[i, i:i+3] = weight[i:i+3] / np.sum(weight[i:i+3])
        #     smoothing_matrix[i, i] = standard_smoothing_matrix[i, i] * (1 + 2*weight[i] / np.sum(weight[i-1:i + 2]) )
        #     smoothing_matrix[i, i-1] = (1 - smoothing_matrix[i, i]) / 2
        #     smoothing_matrix[i, i+1] = (1 - smoothing_matrix[i, i]) / 2
        #     # print(weight[i] / np.sum(weight[i-1:i + 2]))
        # smoothing_matrix[-1, -2] = weight[-2] / np.sum(weight[-2:])
        # smoothing_matrix[-1, -1] = weight[-1] / np.sum(weight[-2:])
        #
        # # print(smoothing_matrix)
        #
        # theta = np.matmul(smoothing_matrix, theta)
        # theta = theta / sum(theta)

        # sigma = np.mean(np.fabs(np.diff(theta)) / np.sum(np.fabs(np.diff(theta))))
        # smoothness = np.sum(np.diff(np.diff(theta)) ** 2)
        # smoothness = pd.DataFrame(theta)[0].autocorr(lag=1)
        # print(smoothness)
        # if smoothness < smoothness_last_round:
        #     sigma_spatial = sigma_spatial * 1.5
            # sigma = sigma * 2
        # else:
        #     sigma_spatial = sigma_spatial / 1.5
            # sigma = sigma / 2
        # decay_times = r // 100
        # sigma_spatial = sigma_spatial * np.exp(-5e-4 * decay_times)
        # sigma_spatial = np.clip(sigma_spatial, 0.1, np.infty)
        sigma_spatial = 0.01 + (1 - 0.01) * 0.5 * (1 - np.cos(np.pi * r / 50))
        # sigma = np.clip(sigma, 1e-10, 1)
        # sigma = np.clip(sigma, 0.1, 1)
        # sigma = np.mean(np.fabs(np.diff(theta)))
        # print("sigma_spatial", sigma_spatial)
        # print("sigma", sigma)

        theta = bf.bilateral_filter_1d(theta, diameter=5, sigma_spatial=sigma_spatial, sigma_intensity=sigma/3)

        # scale = 1/2 + (1 - 1/2) * 0.5 * (1 + np.cos(np.pi * r / 10))
        # smoothing_matrix = np.copy(standard_smoothing_matrix)
        # temp = np.copy(standard_smoothing_matrix[1:-2])
        # mark = temp > 1/4
        # temp[temp > 0] = (1 - scale) / 2
        # temp[mark] = scale
        # smoothing_matrix[1:-2] = temp

        # print(smoothing_matrix)
        # theta_2 = np.matmul(smoothing_matrix, theta)
        # theta_2 = theta_2 / sum(theta_2)
        # theta = theta * 1 / 2 + theta_2 * 1 / 2


        # theta = bf.bilateral_filter_1d_loop(theta, theta, diameter=5, sigma_spatial=sigma_spatial, sigma_intensity=sigma)
        # theta = np.matmul(smoothing_matrix, theta)
        theta = theta / sum(theta)

        # print(theta)

        # if r == 9000:
        #     smoothness = np.sum(np.diff(np.diff(theta))**2)
        #     print("smoothness", smoothness)

        # if r > 9000:
        #     first_diff = theta[1:] - theta[:-1]  # first difference
        #     first_diff = np.array([[np.fabs(x)] for x in first_diff])
        #     label = np.array([0])
        #     kmeans = KMeans(n_clusters=2, random_state=0, n_init="auto").fit(first_diff)  # 0 is small-error cluster, 1 is large-error cluster
        #     label = np.append(label, kmeans.labels_)
        #     # label = np.logical_or(label_old, label)
        #     # label_old = label
        #     # print(label)
        #     # last_theta = np.copy(theta)
        #     frozen_theta = theta[label]
        #
        #     theta = np.matmul(smoothing_matrix, theta)
        #     theta[label] = frozen_theta
        #     theta = theta / sum(theta)

        theta_last_round = np.copy(theta)
        smoothness_last_round = np.sum(np.diff(np.diff(theta)) ** 2)

        logliklihood = np.inner(ns_hist, np.log(np.matmul(transform, theta)))
        imporve = logliklihood - old_logliklihood

        # if r > 1 and abs(imporve) < loglikelihood_threshold:
            # print("stop when", imporve / old_logliklihood, loglikelihood_threshold)
            # break

        old_logliklihood = logliklihood

        r += 1
    # theta = theta * 1 / 2 + theta_2 * 1 / 2
    # theta = theta / np.sum(theta)
    return theta

if __name__ == "__main__":
    index =3
    print("SSW-newest_1")
    print("index=",index)
    data,n,fixed_bin_num = dataset_process(index)

    # data = np.repeat(data, 10)

    #n = np.size(data)
    high = np.max(data)
    low = np.min(data)


    # data_with_fake_user = np.append(data, np.random.uniform(l, h, size=fake_user_num))

    epsall = [0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.5, 1]
    bin_num = 512
    delta = 1e-5

    data = (data - low) / (high - low)
    true_dist, _ = np.histogram(data, range=(0, 1), bins=fixed_bin_num)

    true_dist = true_dist / n
    rq_mean_alpha1 = []
    rq_mean_alpha2 = []
    qu_mean = []
    w1_mean = []
    # print(true_dist)
    for eps in epsall:
        print('eps=',eps)
        b_sw, k = calc_amplified_eps(eps, n, delta)
        rq_distance1 = []
        rq_distance2 = []
        qu_distance = []
        W1_distance = []
        alpha1 = int(0.2*fixed_bin_num)
        alpha2 = int(0.4*fixed_bin_num)
        for _ in range(10):
            bin_num = 512
            if index == 0:
                bin_num = 256
            result = sw(data, 0, 1, k, b_sw, bin_num, bin_num)
            # mark = result < fake_user_num / bin_num
            # result[mark] = fake_user_num / bin_num
            # result = (result - fake_user_num / bin_num)
            # result[result < 0] = 0
            result = result / n
            # print("result sum", np.sum(result))

            # data = (data - low) / (high - low)
            # true_dist, _ = np.histogram(data, range=(0, 1), bins=bin_num)

            rangequery1 = rangequery_diff(result,true_dist,alpha1)
            rq_distance1.append(rangequery1)
            rangequery2 = rangequery_diff(result,true_dist,alpha2)
            rq_distance2.append(rangequery2)
            qutantiles = quantiles_diff(result,true_dist)
            qu_distance.append(qutantiles)
            distance = wasserstein_distance(np.arange(bin_num), np.arange(bin_num), result, true_dist) / bin_num
            W1_distance.append(distance)
        rq_mean_alpha1.append(np.mean(rq_distance1))
        rq_mean_alpha2.append(np.mean(rq_distance2))
        qu_mean.append(np.mean(qu_distance))
        w1_mean.append(np.mean(W1_distance))
    with open('result/SSW-newest_1_results.csv', 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['']+epsall)
        writer.writerow(['rq_0.2'] +rq_mean_alpha1)
        writer.writerow(['rq_0.4'] +rq_mean_alpha2)
        writer.writerow(['qu'] + qu_mean)
        writer.writerow(['w1'] + w1_mean)
    print(rq_mean_alpha1, rq_mean_alpha2, qu_mean, w1_mean)
