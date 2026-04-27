# ASP Algorithm
This repository contains implementations and evaluation tools for four privacy-preserving algorithms: SSW, ASP, PURE and FLIP, with a focus on statistical utility metrics including range queries, quantiles, and Wasserstein distance.

## Project Structure

```
├── README.md               Project overview and instructions
├── main.py                 PURE and FLIP algorithms implementation and evaluation
├── ssw.py                  SSW algorithm implementation and evaluation
├── ASP.py                  ASP algorithm implementation and evaluation
├── algorithms/             Algorithm implementations
│   ├── sp.py               Functions for FLIP algorithm
│   └── tdsc.py             Functions for PURE algorithm
└── alg_and_measure.py      Measurement modules for range queries & quantiles + perturbation functions
```

## Quick Start

### Running PURE and FLIP Algorithms and Evaluation (`main.py`)
- This script evaluates the ​PURE​ and ​FLIP​ privacy-preserving algorithms with multiple parameters and metrics, generating results in CSV format.
- The script performs the following operations:
    1. Processes datasets using function `dataset_process()` (This function should be implemented by users according to their specific data characteristics and requirements.​​)
    2. Evaluates algorithms under various configurations:
       - Privacy budgets (epsilon): [0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.5, 1]
       - Bin numbers (k): [16, 32, 64]
    4. Runs each configuration x times for statistical significance
    5. Evaluates algorithms in four key metrics:
        - Range query accuracy (\alpha=0.2 and \alpha=0.4)
        - Quantiles
        - Wasserstein distance
    6. Outputs results to structured CSV files

### Running SSW Algorithm (`SSW.py`)
- Executes the SSW algorithm and generates a CSV file with its performance in the four metrics.

### Running ASP Algorithm (`ASP.py`)
- Executes the ASP algorithm and generates a CSV file with its performance in the four metrics.

## License
This project is available for research and academic purposes. Please cite appropriately if used in publications.
For detailed implementation details, refer to the comments in each source file.
