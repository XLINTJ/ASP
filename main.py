from concurrent.futures import ThreadPoolExecutor
import csv
import numpy as np
from scipy.stats import wasserstein_distance
from alg_and_measure import execute_algorithm, quantiles_diff, rangequery_diff
from dataset_process import dataset_process


def main():
    index = 0 
    print("pure flip")
    print("index=",index)
    k0 = [16, 32,64]
    epsall = [0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.5, 1]
    # epsall = [0.04]
    local_data,n,fixed_bin_num = dataset_process(index)
    alpha1 = int(0.2*fixed_bin_num)
    alpha2 = int(0.4*fixed_bin_num)
    print('alpha1=',alpha1)
    print('alpha2=',alpha2)
    list_name = [
    'rq_a1-16-pure',
    'rq_a1-16-flip',
    'rq_a1-32-pure',
    'rq_a1-32-flip',
    'rq_a1-64-pure',
    'rq_a1-64-flip',
    'sw_old',
    'ASP',
    '',
    'rq_a2-16-pure',
    'rq_a2-16-flip',
    'rq_a2-32-pure',
    'rq_a2-32-flip',
    'rq_a2-64-pure',
    'rq_a2-64-flip',
    'sw_old',
    'ASP',
    '',
    'qu-16-pure',
    'qu-16-flip',
    'qu-32-pure',
    'qu-32-flip',
    'qu-64-pure',
    'qu-64-flip',
    'sw_old',
    'ASP',
    '',
    'w1-16-pure',
    'w1-16-flip',
    'w1-32-pure',
    'w1-32-flip',
    'w1-64-pure',
    'w1-64-flip',
    'sw_old',
    'ASP'
    ]   
    
    i = 1
    k_vector = np.empty((36, 9), dtype=object)
    k_vector[0,1:] = epsall
    k_vector[1:,0] = list_name
    for epsilon in epsall:
        print('epsilon=',epsilon)
        j = 0
        for k in k0:
            print('k=',k)
            rq_distance1_pure = []
            rq_distance1_flip = []
            rq_distance2_pure = []
            rq_distance2_flip = []
            qu_distance_pure = []
            qu_distance_flip = []
            w1_distance_pure = []
            w1_distance_flip = []
            
            times = 10
            s_pure = s_flip = 0
            for _ in range(times):
                z_pure,z_flip,freq_true,s_pure,s_flip = execute_algorithm(k,epsilon,local_data,n,fixed_bin_num)

                # print("z_pure", z_pure)
                
                future_w1_pure = wasserstein_distance(np.arange(fixed_bin_num), np.arange(fixed_bin_num), z_pure, freq_true)/fixed_bin_num
                future_w1_flip = wasserstein_distance(np.arange(fixed_bin_num), np.arange(fixed_bin_num), z_flip, freq_true)/fixed_bin_num
                future_rq_pure_1 = rangequery_diff(freq_true, z_pure, alpha1)
                future_rq_flip_1 = rangequery_diff(freq_true, z_flip, alpha1)
                future_rq_pure_2 = rangequery_diff(freq_true, z_pure, alpha2)
                future_rq_flip_2 = rangequery_diff(freq_true, z_flip, alpha2) 
                future_qu_pure = quantiles_diff(freq_true, z_pure)
                future_qu_flip = quantiles_diff(freq_true, z_flip)

                rq_distance1_pure.append(future_rq_pure_1)
                rq_distance1_flip.append(future_rq_flip_1)
                rq_distance2_pure.append(future_rq_pure_2)
                rq_distance2_flip.append(future_rq_flip_2)
                qu_distance_pure.append(future_qu_pure)
                qu_distance_flip.append(future_qu_flip)
                w1_distance_pure.append(future_w1_pure)
                w1_distance_flip.append(future_w1_flip)
            
            k_vector[0+2*j+1][i] = np.mean(rq_distance1_pure)
            k_vector[1+2*j+1][i] = np.mean(rq_distance1_flip)
            k_vector[9+2*j+1][i] = np.mean(rq_distance2_pure)
            k_vector[10+2*j+1][i] = np.mean(rq_distance2_flip)
            k_vector[18+2*j+1][i] = np.mean(qu_distance_pure)
            k_vector[19+2*j+1][i] = np.mean(qu_distance_flip)
            k_vector[27+2*j+1][i] = np.mean(w1_distance_pure)
            k_vector[28+2*j+1][i] = np.mean(w1_distance_flip)
            j+=1
        
            print('s_pure:',s_pure)
            print('s_flip:',s_flip)
            # print("pure error", k_vector)
        i+=1  

    with open('result_100/main_result_100_'+str(index)+'.csv', 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(k_vector)


if __name__ == '__main__':
    main()
