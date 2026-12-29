# -*- coding: utf-8 -*-
"""
Cascaded multi-layer perceptron (MLP) model v1.0
Yin Liu and Fayong Liu
Predict MAOC and POC separately
C input sub-model: c_input_index = f(v11, v12, v13, ......)
C retention sub-model: c_input = c_input_index * npp
MAOC/POC = f(c_input, v21, v22, v23, ......)
"""
import os
import pandas as pd
import numpy as np
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import Adam
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
import shap
import time
import multiprocessing

# Basic setting
Y_NAME = 'POC'  # Dependent variable, 'MAOC' or 'POC'
C_INPUT_NAME = 'npp'  # C input variable
X1_LS = ['mat', 'map', 'dem', 'Slope' ]  # Predictors name only for C input sub-model
X_BOTH_LS = ['depa', 'land_use']  # Predictors name for both C input and retention sub-models
X2_LS = ['ST', 'SM', 'Soilloss', 'AlFe', 'CaMg', 'TN', 'ph_h2o', 'cec', 'clay_silt']  # Predictors name only for C retention sub-model
DATABASE = 'v1' # Database name

# Info for nn model
NN_LAYER1 = [len(X1_LS + X_BOTH_LS), 8, 8, 8, 1]  # Neurons of each layer for C input sub-model
NN_LAYER2 = [len(X_BOTH_LS + X2_LS) + 1, 16, 16, 8, 1]  # Neurons of each layer for C retention sub-model
TEST_PCT = 0.2  # Fraction of testing samples, for monitor and validation, TS
# If necessary, try different TRAIN_BATCH_SZ, LEARNING_RATE, EPOCHS or RANDOM_SEED to check the results
TRAIN_BATCH_SZ = 128  # Batch size for training samples, BS
LEARNING_RATE = 0.009  # Learning rate for optimization, LR
EPOCHS = 400  # Total epochs, EP
SHAP_PCT = 1   # Fraction of samples for calculating SHAP values, SS


class NNDataset(Dataset):
    """Load dataset for training and testing"""

    def __init__(self, path, y_name, c_input_name, x1_ls, x_both_ls, x2_ls):
        """Load the .csv or .xlsx/.xls file as a dataframe"""
        if path.endswith('.csv'):
            df = pd.read_csv(path)
        elif path.endswith('.xlsx') or path.endswith('.xls'):
            df = pd.read_excel(path)

        # Store the inputs and outputs
        col = ['lon', 'lat'] + x1_ls + x_both_ls + x2_ls + [c_input_name]
        self.col = col
        df = df[[y_name] + col].dropna()
        self.nony = df[col].values.astype('float32')
        self.y = df[y_name].values.astype('float32').reshape((len(df), 1))  # Ensure correct shape

        # Standardization
        std_col = x1_ls + x_both_ls + x2_ls + [c_input_name]
        self.std_col = std_col
        df_std = (df[std_col] - df[std_col].mean()) / df[std_col].std()
        self.X_std = df_std.values.astype('float32')

    def __len__(self):
        """Number of rows in the dataset"""
        return len(self.y)

    def __getitem__(self, idx):
        """Return the features and target as a tuple"""

        return self.X_std[idx], self.y[idx], self.nony[idx]

    def get_splits(self, test_pct=0.2, train_batch_sz=64, shuffle=True):
        """Get train, develop, and test splits"""
        test_size = round(test_pct * len(self.y))
        train_size = len(self.y) - test_size

        train_set, test_set = random_split(self, [train_size, test_size])

        train_dl_total = DataLoader(train_set, batch_size=train_size, shuffle=False)
        train_dl_batch = DataLoader(train_set, batch_size=train_batch_sz, shuffle=shuffle)
        test_dl = DataLoader(test_set, batch_size=test_size, shuffle=False)

        return train_dl_total, train_dl_batch, test_dl


class MLP(nn.Module):
    """Multi-layer Perceptron (MLP) model"""

    def __init__(self, nn_layer, last_act=False):
        super(MLP, self).__init__()
        layers = []

        # Create hidden layers dynamically based on nn_layer
        for i in range(len(nn_layer) - 1):
            layers.append(nn.Linear(nn_layer[i], nn_layer[i + 1]))

            if i < len(nn_layer) - 2:
                layers.append(nn.ReLU())  # ReLU activation function ([0, x])
        # If last_act is True, apply Sigmoid activation ([0, 1]) to the output layer
        if last_act:
            layers.append(nn.Sigmoid())
        else:
            layers.append(nn.Softplus()) # Softplus activation function [0, inf)
                

        self.network = nn.Sequential(*layers)

    def forward(self, X):
        """Forward pass through the network"""
        X = self.network(X)

        return X


class CascadedModel(nn.Module):
    """Couple 2 MLP sub-models"""
    def __init__(self, nn_model1, nn_model2, n_X1, n_X_both, n_X2):
        """
        :param nn_model1: Carbon input sub-model
        :param nn_model2: Carbon retention sub-model
        :param n_X1: Numbers of predictors only for nn_model1
        :param n_X_both: Numbers of predictors for both nn_model1 and nn_model2
        :param n_X2: Numbers of predictors only for nn_model2
        """
        super(CascadedModel, self).__init__()
        self.nn_model1 = nn_model1
        self.nn_model2 = nn_model2
        self.n_X1 = n_X1
        self.n_X_both = n_X_both
        self.n_X2 = n_X2

    def forward(self, X):
        X1 = X[:, :self.n_X1 + self.n_X_both]
        X2 = X[:, self.n_X1:self.n_X1 + self.n_X_both + self.n_X2]
        xc = X[:, self.n_X1 + self.n_X_both + self.n_X2:]
        # Run sub-model 1 to calculate carbon input index and multiply the total carbon input
        c_idx = self.nn_model1(X1)
        c_input = xc * c_idx
        # Run sub-model2 to calculate the POC/MAOC
        X2_full = torch.cat((X2, c_input), dim=1)
        y = self.nn_model2(X2_full)

        return y
    
    def get_c_idx(self, X):
        # Calculate carbon input index
        X1 = X[:, :self.n_X1 + self.n_X_both]
        c_idx = self.nn_model1(X1)  

        return c_idx


def cal_prediction(cascade_model, inputs):
    """Function to calculate model output"""
    y_mod = cascade_model(inputs)
    c_idx = cascade_model.get_c_idx(inputs)

    return y_mod, c_idx


def cal_loss(cascade_model, inputs, targets):
    """Function to calculate loss"""
    y_mod, _ = cal_prediction(cascade_model, inputs)
    loss_fn = nn.MSELoss()
    loss = loss_fn(y_mod, targets)

    return loss


def plot_scatter(result_df, Y_NAME, outpath):
    """Function to plot scatter for observed vs. predicted MAOC/POC"""
    # Extract observed and predicted values
    y_obs = result_df['obs']
    y_mod = result_df['mod']
    train_mask = result_df['label'] == 0
    test_mask = result_df['label'] == 1

    # Calculate R2 for Train and Test
    r2_train = r2_score(y_obs[train_mask], y_mod[train_mask])
    r2_test = r2_score(y_obs[test_mask], y_mod[test_mask])

    # Plotting
    fig, ax = plt.subplots(figsize=(4, 4), dpi=300)
    ax.scatter(y_obs[train_mask], y_mod[train_mask], color='dimgray', s=8, label=f'Train ($R^2$ = {r2_train:.2f})', alpha=0.5)
    ax.scatter(y_obs[test_mask], y_mod[test_mask], color='steelblue', s=8, label=f'Test ($R^2$ = {r2_test:.2f})', alpha=0.5)

    # 1:1 Line
    xlim = ax.get_xlim()
    ax.plot([xlim[0], xlim[1]], [xlim[0], xlim[1]], color='maroon', linestyle='--', linewidth=1, label='1:1 line', alpha=0.5)

    # Axis labels and legend
    ax.set_xlabel(f"Observed {Y_NAME} (g kg$^-$$^1$)")
    ax.set_ylabel(f"Model {Y_NAME} (g kg$^-$$^1$)")
    ax.legend(ncol=1, loc='upper left', frameon=False)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close(fig)

    return r2_train, r2_test


def plot_loss_curve(loss_df, outpath, column_name='test_loss'):
    """Function to plot del_loss curve over epochs"""
    fig, ax = plt.subplots(figsize=(8, 4), dpi=300)
    loss_df[column_name].plot(ax=ax, linewidth=1.5, linestyle='-', color='steelblue', marker='o', markersize=4, alpha=0.5)

    # Add inset for the last 100 epochs (if there are at least 100 epochs)
    if len(loss_df[column_name]) > 100:
        ax_inset = ax.inset_axes([0.3, 0.6, 0.65, 0.35])  # Define the position of the inset plot
        loss_df[column_name][-100:].plot(ax=ax_inset, linewidth=1.5, linestyle='-', color='steelblue', marker='o', markersize=4, alpha=0.5)

    ax.set_xlabel('Epoch number')
    ax.set_ylabel(column_name)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close(fig)

    return


def eval_model_performance(cascaded_model, train_dl_total, test_dl, nndata, test_loss_ls, random_seed):
    """Evaluate the model performance and save the results"""
    # Calculate predicted values for train and test
    cascaded_model.eval()
    for batch_train, batch_test in zip(train_dl_total, test_dl):
        inputs_train, targets_train, nony_train = batch_train
        inputs_test, targets_test, nony_test = batch_test
    y_mod_train, c_idx_train = cal_prediction(cascaded_model, inputs_train)
    y_mod_test, c_idx_test = cal_prediction(cascaded_model, inputs_test)

    label_train = np.zeros((len(y_mod_train), 1))
    label_test = np.ones((len(y_mod_test), 1))

    # Combine results
    nony = np.vstack((nony_train, nony_test))
    y_obs = np.vstack((targets_train, targets_test))
    inputs = np.vstack((inputs_train, inputs_test))
    y_mod = np.vstack((y_mod_train.detach().numpy(), y_mod_test.detach().numpy()))
    c_idx = np.vstack((c_idx_train.detach().numpy(), c_idx_test.detach().numpy()))
    label = np.vstack((label_train, label_test))

    # Create dataframe to save results
    col_ls = nndata.col + ['obs', 'mod', 'c_input_idx', 'label']
    std_col_ls = nndata.std_col
    std_col_ls = [f"{col}_std" for col in std_col_ls]
    df = pd.DataFrame(np.hstack((nony, y_obs, y_mod, c_idx, label, inputs)), columns=col_ls + std_col_ls)

    # Save results to CSV
    csv_dir = rf"../output/RD_{random_seed}"
    os.makedirs(csv_dir, exist_ok=True)
    outname = f"MLPv1_obs_mod_{Y_NAME}_data{DATABASE}_TS_{TEST_PCT}_BS_{TRAIN_BATCH_SZ}_LR_{LEARNING_RATE}_EP_{EPOCHS}_SP_{SHAP_PCT}.csv"
    outpath = os.path.join(csv_dir, outname)
    df.to_csv(outpath, index=None)
    print(f"Saving {outpath}")

    # Plot scatter of observed vs predicted
    fig_dir = rf"../fig/RD_{random_seed}"
    os.makedirs(fig_dir, exist_ok=True)
    outname = f"MLPv1_obs_mod_{Y_NAME}_data{DATABASE}_TS_{TEST_PCT}_BS_{TRAIN_BATCH_SZ}_LR_{LEARNING_RATE}_EP_{EPOCHS}_SP_{SHAP_PCT}.png"
    outpath = os.path.join(fig_dir, outname)
    r2_train, r2_test = plot_scatter(df, Y_NAME, outpath)
    print(f"Saving {outpath}")
    # Save R2
    r2_df = pd.DataFrame([[r2_train, r2_test]], columns=['r2_train', 'r2_test'])
    r2_dir = rf"../output/all_r2"
    os.makedirs(r2_dir, exist_ok=True)
    outname = f"MLPv1_r2_{Y_NAME}_data{DATABASE}_TS_{TEST_PCT}_BS_{TRAIN_BATCH_SZ}_LR_{LEARNING_RATE}_EP_{EPOCHS}_SP_{SHAP_PCT}_RD_{random_seed}.csv"
    outpath = os.path.join(r2_dir, outname)
    r2_df.to_csv(outpath, index=None)
    print(f"Saving {outpath}")

    # Loss results
    loss_df = pd.DataFrame(test_loss_ls, columns=['test_loss'])
    outname = f"MLPv1_loss_{Y_NAME}_data{DATABASE}_TS_{TEST_PCT}_BS_{TRAIN_BATCH_SZ}_LR_{LEARNING_RATE}_EP_{EPOCHS}_SP_{SHAP_PCT}.csv"
    outpath = os.path.join(csv_dir, outname)
    loss_df.to_csv(outpath, index=None)
    print(f"Saving {outpath}")

    # Plot loss curve
    outname = f"MLPv1_loss_{Y_NAME}_data{DATABASE}_TS_{TEST_PCT}_BS_{TRAIN_BATCH_SZ}_LR_{LEARNING_RATE}_EP_{EPOCHS}_SP_{SHAP_PCT}.png"
    outpath = os.path.join(fig_dir, outname)
    plot_loss_curve(loss_df, outpath)
    print(f"Saving {outpath}")

    return df


def save_and_visualize_shap(shap_values, shap_samples, other_samples, model_name, col_ls, other_col_ls, random_seed):
    """Function to save SHAP values to CSV and generate visualizations (summary plot and dependence plot)"""
    shap_values = np.squeeze(np.array(shap_values))
    X = shap_samples.detach().numpy()

    # Save SHAP values as CSV
    std_col_ls = [f"{col}_std" for col in col_ls]
    shap_col_ls = [f"{col}_shap" for col in col_ls] # Columns name for SHAP values
    df = pd.DataFrame(np.hstack((other_samples, X, shap_values)), columns=other_col_ls + std_col_ls + shap_col_ls)
    csv_dir = rf"../output/RD_{random_seed}"
    outname = f"MLPv1_shap_values_{model_name}_{Y_NAME}_data{DATABASE}_TS_{TEST_PCT}_BS_{TRAIN_BATCH_SZ}_LR_{LEARNING_RATE}_EP_{EPOCHS}_SP_{SHAP_PCT}.csv"
    outpath = os.path.join(csv_dir, outname)
    df.to_csv(outpath, index=False)
    print(f"Saving {outpath}")

    # Feature importance (bar-style summary plot)
    shap.summary_plot(shap_values, X, feature_names=col_ls, plot_type="bar", show=False)
    fig = plt.gcf()
    ax = plt.gca()
    fig.set_size_inches(8, 8)
    ax.set_ylabel("Features")
    plt.tight_layout()
    fig_dir = rf"../fig/RD_{random_seed}"
    outname = f"MLPv1_shap_summary_{model_name}_{Y_NAME}_data{DATABASE}_TS_{TEST_PCT}_BS_{TRAIN_BATCH_SZ}_LR_{LEARNING_RATE}_EP_{EPOCHS}_SP_{SHAP_PCT}.png"
    outpath = os.path.join(fig_dir, outname)
    plt.savefig(outpath, dpi=300)
    plt.close(fig)
    print(f"Saving {outpath}")

    # Dependence plot (one sub-plot per feature)
    n_features = len(col_ls)
    n_cols = 3
    n_rows = int(np.ceil(n_features / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3 * n_rows), dpi=300)
    # Ensure axes is a 2D array
    if n_rows == 1:
        axes = np.array(axes).reshape(1, -1)
    # Plot each feature's dependence plot
    if model_name == 'c_re_model':
        col_name = 'c_input_idx'
        key_name = 'Carbon input index'
    else:
        col_name = 'mod'
        key_name = Y_NAME
    shap_values = np.hstack((shap_values, df[col_name].values.reshape((-1, 1))))
    X = np.hstack((X, df[col_name].values.reshape((-1, 1))))
    for i in range(n_features):
        row = i // n_cols
        col = i % n_cols
        ax = axes[row, col]
        shap.dependence_plot(i, shap_values, X, feature_names=col_ls + [key_name], interaction_index=-1, ax=ax, show=False)
    # Turn off unused subplots (if n_features is not a multiple of n_cols)
    for j in range(n_features, n_rows * n_cols):
        row = j // n_cols
        col = j % n_cols
        axes[row, col].axis("off")
    plt.tight_layout()
    outname = f"MLPv1_shap_dependency_{model_name}_{Y_NAME}_data{DATABASE}_TS_{TEST_PCT}_BS_{TRAIN_BATCH_SZ}_LR_{LEARNING_RATE}_EP_{EPOCHS}_SP_{SHAP_PCT}.png"
    outpath = os.path.join(fig_dir, outname)
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saving {outpath}")

    return


def compute_shap(cascaded_model, nn_model1, nn_model2, df, x1_ls, x_both_ls, x2_ls, xc_name, random_seed, shap_pct=0.2):
    """Function to calculate SHAP values and save the results"""
    cascaded_model.eval()
    
    # Select samples for SHAP
    all_samples = torch.from_numpy(df.values).float()
    sample_sz = int(len(all_samples) * shap_pct)
    n_predictor = len(x1_ls) + len(x_both_ls) + len(x2_ls) + 1
    indices = torch.randperm(len(all_samples))[:sample_sz]
    samples = all_samples[indices]
    shap_samples = samples[:, -n_predictor:]
    other_samples = samples[:, :-n_predictor].detach().numpy()
    other_col_ls = df.columns.tolist()[:-n_predictor]   # Columns name for other features
    
    # SHAP value for cascaded model
    # Note: shap.DeepExplainer does not return a distribution of SHAP values.
    # It computes SHAP using deterministic gradient-based rules rather than sampling.
    # See detail in https://doi.org/10.48550/arXiv.1705.07874
    # If you want to assess uncertainty in SHAP values:
    # 1) Use a smaller shap_pct and run SHAP multiple times — different background
    #    subsets will produce slightly different SHAP values.
    # 2) Alternatively, use shap.KernelExplainer. It samples many subsets of
    #    background data (Monte Carlo), giving a more accurate SHAP estimate,
    #    but with much higher computational cost.
    explainer_cascaded = shap.DeepExplainer(cascaded_model, shap_samples)
    shap_values_cascaded = explainer_cascaded.shap_values(shap_samples, check_additivity=False)
    
    # SHAP value for sub-model 1 (nn_model1)
    n_X1 = len(x1_ls)
    n_X_both = len(x_both_ls)
    n_X2 = len(x2_ls)
    shap_samples1 = shap_samples[:, :n_X1 + n_X_both]
    explainer_nn1 = shap.DeepExplainer(nn_model1, shap_samples1)
    shap_values_nn1 = explainer_nn1.shap_values(shap_samples1, check_additivity=False)
    
    # SHAP value for sub-model 2 (nn_model2)
    X2 = shap_samples[:, n_X1:n_X1 + n_X_both + n_X2]
    xc = shap_samples[:, n_X1 + n_X_both + n_X2:]
    c_idx = nn_model1(shap_samples1)
    c_input = xc * c_idx
    shap_samples2 = torch.cat((X2, c_input), dim=1)
    explainer_nn2 = shap.DeepExplainer(nn_model2, shap_samples2)
    shap_values_nn2 = explainer_nn2.shap_values(shap_samples2, check_additivity=False)

    # Visualization and save results for each model
    col_ls = x1_ls + x_both_ls + x2_ls + [xc_name]  # Columns name for predictors
    save_and_visualize_shap(shap_values_cascaded, shap_samples, other_samples, "cascaded_model", col_ls, other_col_ls, random_seed)
    col_ls = x1_ls + x_both_ls
    save_and_visualize_shap(shap_values_nn1, shap_samples1, other_samples, "c_in_model", col_ls, other_col_ls, random_seed)
    col_ls = x_both_ls + x2_ls + ['c_input']
    save_and_visualize_shap(shap_values_nn2, shap_samples2, other_samples, "c_re_model", col_ls, other_col_ls, random_seed)
    
    return


def calibration(nndata, random_seed):
    """Model calibration process"""
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)

    # Get train and test data
    train_dl_total, train_dl_batch, test_dl = nndata.get_splits(TEST_PCT, TRAIN_BATCH_SZ, shuffle=True)
    for batch_test in test_dl:
        inputs_test, targets_test, _ = batch_test

    # Calibrate model
    print("Start calibration ......")
    test_loss_ls = []

    # Initialize MLP models
    nn_c_in = MLP(NN_LAYER1, last_act=True)
    nn_c_re = MLP(NN_LAYER2, last_act=False)
    cascaded_model = CascadedModel(nn_c_in, nn_c_re, len(X1_LS), len(X_BOTH_LS), len(X2_LS))
    optimizer = Adam(cascaded_model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCHS):
        # Calibrate at mini batches
        cascaded_model.train()
        for inputs, targets, _ in train_dl_batch:
            optimizer.zero_grad()
            train_loss = cal_loss(cascaded_model, inputs, targets)
            train_loss.backward()
            optimizer.step()

        # Testing loss
        cascaded_model.eval()
        with torch.no_grad():
            test_loss = cal_loss(cascaded_model, inputs_test, targets_test)
            test_loss_ls.append(test_loss.detach().numpy())

        # Print progress every 100 epochs
        if (epoch % 100 == 0) or (epoch == EPOCHS - 1):
            print(f"\nEpoch {epoch + 1}, testing loss: {test_loss:.2f}")

    print("Finish calibration!")
    
    # Evaluate model performance
    df = eval_model_performance(cascaded_model, train_dl_total, test_dl, nndata, test_loss_ls, random_seed)

    # Compute SHAP value
    compute_shap(cascaded_model, nn_c_in, nn_c_re, df, X1_LS, X_BOTH_LS, X2_LS, C_INPUT_NAME, random_seed, SHAP_PCT)

    return


def main():
    suffix = '.xlsx' if DATABASE == 'v1' else '.csv'
    path = rf"../data/MAOC_POC_{DATABASE}{suffix}"
    nndata = NNDataset(path, Y_NAME, C_INPUT_NAME, X1_LS, X_BOTH_LS, X2_LS)
    
    # Generate 30 random seeds with 42 as the first seed, RD
    random.seed(42)
    nums = list(range(0, 10000))
    nums.remove(42)
    random.shuffle(nums)
    random_seed_ls = [42] + nums[:29]

    # Multiprocessing setup
    n_worker = min(len(random_seed_ls), multiprocessing.cpu_count())
    
    with multiprocessing.Pool(processes=n_worker) as pool:
        # Currently, use only first seed, remove [0:1] for full run
        pool.starmap(calibration, [(nndata, random_seed) for random_seed in random_seed_ls])
    
    return


if __name__ == "__main__":
    t1 = time.time()
    main()
    t2 = time.time()
    running_time = t2 - t1
    hours = int(running_time // 3600)
    minutes = int((running_time % 3600) // 60)
    seconds = int(running_time % 60)
    print(f"Running time: {hours} h, {minutes} min, {seconds} s")