import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

root = 'D:/Capstone/'
## Part 1: Calculation correlation matrix for Haralick Features on cut size = 3mm

size = "3mm"
col_names = ["V" + str(i) for i in range(1, 14)]  # starting from 1 for haralick features
train_path = root + 'Images/Cuts/'+size+'/' + "train" + size + ".csv"
df = pd.read_csv(train_path, header=0, names=['path', 'label'] + col_names)
X = df[df.columns[2:]]

scale = StandardScaler()
X = scale.fit_transform(X)
X = pd.DataFrame(X, columns=col_names)

corr_mat = X.corr()
sns.heatmap(corr_mat).set(title="Correlation matrix for Haralick features (size: "+size+")")
plt.savefig(root + 'Submission/results/Step2_Correlation_matrix_'+size+'.png')
plt.show()

# Part 2: Finding best features for each cut size using p-value interpretation on Logit model

sf = []

for i in range(1,10):
    size = str(i) + "mm"
    col_names = [ "V" + str(i) for i in range(1, 14) ] # starting from 1 for haralick features
    train_path = root + 'Images/Cuts/'+size+'/'+"train"+size+".csv"
    df = pd.read_csv(train_path, header=0, names = ['path', 'label'] + col_names)
    X = df[df.columns[2:]]

    scale = StandardScaler()
    X = scale.fit_transform(X)
    X = pd.DataFrame(X, columns = col_names)

    # run logistic regression model

    y = df['label']
    logit_model = sm.Logit(y,X)
    result = logit_model.fit()
    if size == '3mm': print(result.summary())
    selected_features = ['label']
    for i in range(len(result.pvalues)):
        if result.pvalues[i] < 0.05:
            selected_features.append("V"+str(i+1))

    sf.append([size,selected_features])


sf_df = pd.DataFrame(sf, columns=['size', 'features'])
print('-'*50)
print(sf_df)

sf_df.to_csv(root + "Submission/results/Step2_best_features_logit.csv", index=False)