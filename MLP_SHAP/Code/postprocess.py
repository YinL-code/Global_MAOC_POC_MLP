# Code for postprocessing


import os
import pandas as pd
import matplotlib.pyplot as plt
from POC import C_INPUT_NAME, X1_LS, X_BOTH_LS, X2_LS


# Define column names used for each model
USECOLS = {
    'cascaded_model': X1_LS + X_BOTH_LS + X2_LS + [C_INPUT_NAME],
    'c_in_model': X1_LS + X_BOTH_LS,
    'c_re_model': X_BOTH_LS + X2_LS + [C_INPUT_NAME, 'c_input_idx']
}


def get_valid_rds(varname, indir, ourdir_base):
    '''
    Function to get random seeds of valid results
    Criteria: test R2 > 0.5

    '''

    files = os.listdir(indir)
    files = [f for f in files if varname in f]
    files.sort()

    rds = []
    for f in files:
        inpath = os.path.join(indir, f)
        df = pd.read_csv(inpath)
        df['r2_diff'] = df['r2_train'] - df['r2_test']
        df['rd'] = int(f.split('_')[-1].split('.')[0])
        if (df['r2_test'].iloc[0] > 0.5):# and (df['r2_diff'].iloc[0] < 0.2): # if necessary
            rds.append(df)

    # Save results
    rds_df = pd.concat(rds)
    outdir = os.path.join(ourdir_base, varname)
    os.makedirs(outdir, exist_ok=True)
    outname = f'valid_random_seeds.csv'
    outpath = os.path.join(outdir, outname)
    rds_df.to_csv(outpath, index=False)
    print(f"Saving {outpath}")

    return rds_df


def get_valid_shap(varname, model_name, indir_base, rds_df, outdir_base):
    '''
    Function to get shap values across all valid random seeds

    '''

    mean_shaps = []
    var_shaps = [[] for _ in range(len(USECOLS[model_name]))]
    
    for rd in rds_df['rd'].values:
        indir = os.path.join(indir_base, f'RD_{rd}')
        files = os.listdir(indir)
        key = f'{model_name}_{varname}'
        infile = [f for f in files if key in f][0]
        shap_cols = [f'{col}_shap' for col in USECOLS[model_name]]
        if model_name == 'c_re_model':
            shap_cols.remove(f'{C_INPUT_NAME}_shap')
            shap_cols[shap_cols.index('c_input_idx_shap')] = 'c_input_shap'
        df = pd.read_csv(os.path.join(indir, infile), usecols=USECOLS[model_name] + shap_cols)
        col_ls = USECOLS[model_name].copy()
        if model_name == 'c_re_model':
            df['c_input'] = df[C_INPUT_NAME] * df['c_input_idx']
            col_ls.remove(C_INPUT_NAME)
            col_ls[col_ls.index('c_input_idx')] = 'c_input'
        # Calculate abs first then average for shap
        df_mean = df[shap_cols].abs().mean(axis=0)
        mean_shaps.append(df_mean)
        # Get original and shap value of each variable
        for i, col in enumerate(col_ls):
            var = df[[col, f'{col}_shap']]
            var.columns = [f'{col}_{rd}', f'{col}_shap_{rd}']
            var_shaps[i].append(var)
    
    # Save results
    outdir = os.path.join(outdir_base, varname)
    os.makedirs(outdir, exist_ok=True)
    # Mean shap
    df_mean = pd.DataFrame(mean_shaps).mean(axis=0)
    df_std = pd.DataFrame(mean_shaps).std(axis=0)
    mean_shap_df = pd.concat([df_mean, df_std], axis=1, keys=['mean', 'std'])
    mean_shap_df.index = mean_shap_df.index.str.replace('_shap', '')
    mean_shap_df = mean_shap_df.sort_values(by='mean', ascending=True)
    outname = f"mean_shap_{model_name}.csv"
    outpath = os.path.join(outdir, outname)
    mean_shap_df.to_csv(outpath)
    print(f"Saving {outpath}")
    # Shap values of each variable
    var_shap_ls = []
    for i, col in enumerate(col_ls):
        df = pd.concat(var_shaps[i], axis=1)
        outname = f"shap_{model_name}_{col}.csv"
        outpath = os.path.join(outdir, outname)
        df.to_csv(outpath)
        print(f"Saving {outpath}")
        var_shaps.append(df)
    
    return mean_shap_df, var_shap_ls


def plot_mean_shap(varname, model_name, mean_shap_df, outdir_base):
    '''
    Function to plot mean shap values

    '''

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(mean_shap_df.index, 
            mean_shap_df['mean'], 
            xerr=mean_shap_df['std'], 
            capsize=3, 
            color='steelblue', 
            edgecolor='black', 
            alpha=0.5)

    ax.set_xlabel('Mean SHAP Value')
    ax.set_title(f'{varname}: {model_name}')
    plt.tight_layout()
    
    outdir = os.path.join(outdir_base, varname)
    os.makedirs(outdir, exist_ok=True)
    outname = f"mean_shap_{model_name}.png"
    outpath = os.path.join(outdir, outname)
    plt.savefig(outpath, dpi=300)
    plt.close(fig)
    print(f"Saving {outpath}")

    return


def main():

    indir_base = r'../output'
    indir_r2 = r'../output/all_r2'
    outdir_base_data = r'../output_post'
    os.makedirs(outdir_base_data, exist_ok=True)
    outdir_base_fig = r'../fig_post'
    varnames = ['POC', 'MAOC']
    model_names = ['cascaded_model', 'c_in_model', 'c_re_model']
    for varname in varnames:
        rds_df = get_valid_rds(varname, indir_r2, outdir_base_data)
        for model_name in model_names:
            mean_shap_df, var_shap_ls = get_valid_shap(varname, model_name, indir_base, rds_df, outdir_base_data)
            plot_mean_shap(varname, model_name, mean_shap_df, outdir_base_fig)

    return


if __name__ == '__main__':

    main()

