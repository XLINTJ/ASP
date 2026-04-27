import numpy as np
import pandas as pd
import scipy
from scipy import stats
from alg_and_measure import rangequery_diff,quantiles_diff
from dataset_process import dataset_process
from scipy.stats import wasserstein_distance
import scipy.special
from scipy.special import comb
from numpy import linalg as LA
import sys
import matplotlib.pyplot as plt
#sys.path.append("../privacy_amplification_by_blanket_decomposition")
# from sw_fake_user_privacy_amplication_calc import calc_amplified_eps
from ssw_privacy_amplication_calc import calc_amplified_eps
import csv

#fig = plt.figure()

def sw(ori_samples, l, h, eps, fake_user_times, randomized_bins=1024, domain_bins=1024):
    ee = np.exp(eps)
    w = ((eps * ee) - ee + 1) / (2 * ee * (ee - 1 - eps)) * 2
    p = ee / (w * ee + 1)
    q = 1 / (w * ee + 1)

    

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
    return EMS(n, ns_hist, transform, max_iteration, fake_user_times, loglikelihood_threshold) * len(noisy_samples)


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

def EMS(n, ns_hist, transform, max_iteration, fake_user_times, loglikelihood_threshold):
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

        # Smoothing step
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

if __name__ == "__main__":
    index = 3
    print("sw_old")
    print("index=",index)
    data,n,fixed_bin_num = dataset_process(index)
    #data = np.load('normal_numerical.npy')

    #n = np.size(data)
    high = np.max(data)
    low = np.min(data)

    kk = 0
    fake_user_num = n * kk
    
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
    
    for eps in epsall:
        eps0 = calc_amplified_eps(eps, n, delta)
        print('eps',eps)
        #print("eps0", eps0)
        
        rq_distance1 = []
        rq_distance2 = []
        qu_distance = []
        W1_distance = []
        # alpha1 = int(0.1*fixed_bin_num)
        alpha1 = int(0.2*fixed_bin_num)
        alpha2 = int(0.4*fixed_bin_num)
        for _ in range(10):
            bin_num = 512
            if index == 0:
                bin_num = 256
            result = sw(data, 0, 1, eps0, kk, bin_num, bin_num)
            result = result / n
                
            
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

        # print(np.mean(rq_distance1))
        # print(np.mean(rq_distance2))
       # print(np.mean(rq_distance3))
        # print(np.mean(qu_distance))
        # print(np.mean(W1_distance))
    with open('result_100/sw_old_results_100_'+str(index)+'.csv', 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['']+epsall)
        writer.writerow(['rq_0.2'] +rq_mean_alpha1)
        writer.writerow(['rq_0.4'] +rq_mean_alpha2)
        writer.writerow(['qu'] + qu_mean)
        writer.writerow(['w1'] + w1_mean)
    print(rq_mean_alpha1, rq_mean_alpha2, qu_mean, w1_mean)
