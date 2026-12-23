# UniCO: On Unified Combinatorial Optimization via Problem Reduction to Matrix-Encoded General TSP

This is the official implementation of our **ICLR 2025** paper "[UniCO: On Unified Combinatorial Optimization via Problem Reduction to Matrix-Encoded General TSP](https://openreview.net/forum?id=yEwakMNIex)".

> 🎉 **News!** We are building a suite of standardized benchmarks, toolkits, and shared resources for neural combinatorial optimization (NCO) and AI for optimization (AI4Opt). Explore [**Our Systematic Benchmark Works**](#nco-benchmarks).

## Brief Introduction
**Abstract:** Various neural solvers have been devised for combinatorial optimization (CO), which are often tailored for specific problem types, ranging from TSP, CVRP to SAT, etc. Yet, it remains an open question how to achieve universality regarding problem representing and learning with a general framework. This paper first proposes **UniCO**, to unify a set of CO problems by reducing them into the general TSP form featured by distance matrices. The applicability of this strategy is dependent on the efficiency of the problem reduction and solution transition procedures, which we show that at least ATSP, HCP, and SAT are readily feasible. The hope is to allow for the effective and even simultaneous use of as many types of CO instances as possible to train a neural TSP solver, and optionally finetune it for specific problem types. In particular, unlike the prevalent TSP benchmarks based on Euclidean instances with 2-D coordinates, our focused domain of general TSP could involve non-metric, asymmetric or discrete distances without explicit node coordinates, which is much less explored in TSP literature while poses new intellectual challenges. Along this direction, we devise two neural TSP solvers with and without supervision to conquer such matrix-formulated input, respectively: 1) **MatPOENet** and 2) **MatDIFFNet**. The former is a reinforcement learning-based sequential model with pseudo one-hot embedding (POE) scheme; and the latter is a Diffusion-based generative model with the mix-noised reference mapping scheme. Extensive experiments on ATSP, 2DTSP, HCP- and SAT-distributed general TSPs demonstrate the strong ability of our approaches towards arbitrary matrix-encoded TSP with structure and size variation.


![fig1](./imgs/pics-framework.png)
Fig 1. The 3-step workflow of the UniCO learning framework, which is orthogonal and adaptable to different backbone models capable of solving general TSP.

![fig2](imgs/pics-model-structure.png)
Fig 2. General structure of the two proposed instantiation models, MatPOENet and MatDIFFNet, for UniCO.


This repository provides the implementation of **MatPOENet**, **MatDIFFNet** and **UniCO-DIMES**, which is in part developed on top of the code foundation of [MatNet](https://github.com/yd-kwon/MatNet), [T2TCO](https://github.com/Thinklab-SJTU/Fast-T2T), and [DIMES](https://github.com/DIMESTeam/DIMES). Experimental evaluations are conducted on **ATSP, 2DTSP, HCP- and SAT-distributed general TSPs**.

## Experimental Environment

- Basics
```bash
pip install torch==2.0.1
pip install scipy==1.10.1
pip install --no-index torch-scatter -f https://pytorch-geometric.com/whl/torch-2.0.1+cu117.html
pip install --no-index torch-sparse -f https://pytorch-geometric.com/whl/torch-2.0.1+cu117.html
pip install --no-index torch-spline-conv -f https://pytorch-geometric.com/whl/torch-2.0.1+cu117.html
pip install --no-index torch-cluster -f https://pytorch-geometric.com/whl/torch-2.0.1+cu117.html
```
- Additionally, MatDIFFNet is implemented with pytorch-lightning and ml4co-kit.
```bash
pip install wandb==0.16.3
pip install pytorch-lightning==2.0.1
pip install ml4co-kit
```
- **New!** We have added the implementation of both MatPOENet and MatDIFFNet upon [Jittor](https://cg.cs.tsinghua.edu.cn/jittor/), a high-performance deep learning framework based on JIT compiling and meta-operators, as a parallel alternative to PyTorch for your research and development needs. Jittor can be installed via
```
python -m pip install jittor
```
Our implementation is supported by Jittor-1.3.9.14.

## Pre-trained Weights
- MatPOENet: Pre-trained weights can be downloaded [here](https://drive.google.com/file/d/16mDY9HVzDdyFnqrL6YnrQ2lS8twscD_o/view?usp=sharing).

- MatDIFFNet: Pre-trained weights can be downloaded [here](https://drive.google.com/drive/folders/1YHzcji4rqL2hxMpZWpZcmp7KKvv8ukJT?usp=sharing).

- UniCO-DIMES: Pre-trained weights are provided with codes. 

Please place the unzipped `.pt` files under `ckpts` folder for evaluation. 

## Test Datasets
We provide the full test data for fair and consistent comparison of future research:
- MatPOENet. `N = 20` data are provided with codes (./data). Please download datasets for other scales [here](https://drive.google.com/file/d/17LINJtArttm8ba6VEQ4XdfGjuz-ZMl3I/view?usp=sharing) and place `val_sets` and `test_sets` under `data` folder for full evaluation and testing. 

- MatDIFFNet. Please download datasets [here](https://drive.google.com/drive/folders/1HI-0GR9rh9HLFM7ouf8Jpn4WAY1CuDf4?usp=sharing).

## Training Datasets
- For UniCO-MatPOENet and UniCO-DIMES, batched instances of all problem types are generated synchronously during training. 

- For UniCO-MatDIFFNet, training data of binary distances (i.e., HCP and SAT) are generated on the fly, while training data for TSP and ATSP require preparation in advance by running `utils/generate_data.py`. Note that the datasets are generated in txt format and need to be specified in `MatDIFFNet/train.py`.

## Quickstart 
### UniCO-MatPOENet
Run following lines for your quick reference on TSP-20:
```
cd MatPOENet # or MatPOENet_jittor
python train.py
python test.py
```

### UniCO-MatDIFFNet
Run following lines for your quick reference on TSP-50:
```
cd MatDIFFNet # or MatDIFFNet_jittor
python train.py
python test.py
```

### UniCO-DIMES
Run following lines for your quick reference on TSP-20:
```
cd UniCO-DIMES
python train.py
python test.py
```

<a name="nco-benchmarks"></a>

## 📈 Our Systematic Benchmark Works

We are systematically building a foundational framework for ML4CO/AI4Opt with a collection of resources that complement each other in a cohesive manner.

⭐ [ML4MILP-Bench (ICLR 2027)](https://github.com/Thinklab-SJTU/ML4MILP-Bench) benchmarks neural primal heuristics for mixed-integer linear programming (MILP). It separates variable scoring, assignment construction, and solution refinement so researchers can measure how much neural predictions and solver-backed search each contribute to performance.

⭐ [M²GenCO (ICML 2026)](https://github.com/Thinklab-SJTU/M2GenCO) studies problem distributions themselves as reusable meta-learning tasks. It extends the ML4CO-Bench-101 setting with meta-pretraining, standardized support-query adaptation splits, and released checkpoints for evaluating how generative CO solvers transfer across distributions and problem families.

⭐ [ML4CO-Bench-101 (NeurIPS 2025)](https://github.com/Thinklab-SJTU/ML4CO-Bench-101): a benchmark that categorizes neural combinatorial optimization (NCO) solvers by solving paradigms, model designs, and learning strategies. It evaluates applicability and generalization of different NCO approaches across a broad range of combinatorial optimization problems to uncover universal insights that can be transferred across various domains of ML4CO.

⭐ [ML4TSPBench (ICLR 2025)](https://github.com/Thinklab-SJTU/ML4TSPBench): a benchmark focusing on exploring the TSP for representativeness. It offers a deep dive into various methodology designs, enabling comparisons and the development of specialized algorithms.

⭐ [PredictiveCO-Benchmark (NeurIPS 2024)](https://github.com/Thinklab-SJTU/PredictiveCO-Benchmark): a benchmark for decision-focused learning (DFL) approaches on predictive combinatorial optimization problems.

⭐ [ML4CO-Kit (Since 2023)](https://github.com/Thinklab-SJTU/ML4CO-Kit), a general-purpose toolkit that provides implementations of common algorithms used in ML4CO, along with basic training frameworks, traditional solvers and data generation tools. It aims to simplify the implementation of key techniques and offer a solid base for developing machine learning models for COPs.

⭐ [Awesome-ML4CO (Since 2021)](https://github.com/Thinklab-SJTU/awesome-ml4co), a curated collection of literature in the ML4CO field, organized to support researchers in accessing both foundational and recent developments.

## Citation and Credits
If you find this work useful, please cite our paper as:
```
@inproceedings{
pan2025unico,
title={Uni{CO}: On Unified Combinatorial Optimization via Problem Reduction to Matrix-Encoded General {TSP}},
author={Wenzheng Pan and Hao Xiong and Jiale Ma and Wentao Zhao and Yang Li and Junchi Yan},
booktitle={The Thirteenth International Conference on Learning Representations},
year={2025},
url={https://openreview.net/forum?id=yEwakMNIex}
}
```
