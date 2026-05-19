import pandas as pd
from sklearn.preprocessing import StandardScaler

root = 'D:/Capstone/'
size = '3mm'
selected_features = ['label', 'V3', 'V5', 'V6', 'V8', 'V9', 'V13']
col_names = [ "V" + str(i) for i in range(1, 14) ] # starting from 1 for haralick features

train_path = root + 'Images/Cuts/'+size+'/'+"train"+size+".csv"
train_df = pd.read_csv(train_path, header=0, names = ['path', 'label'] + col_names)

test_path = root + 'Images/Cuts/'+size+'/'+"test"+size+".csv"
test_df = pd.read_csv(test_path, header=0, names = ['path', 'label'] + col_names)

combined_data = pd.concat([train_df, test_df])[selected_features]

X = combined_data[combined_data.columns[1:]]
scale = StandardScaler()
X = scale.fit_transform(X)
X = pd.DataFrame(X, columns=selected_features[1:])

X['label'] = list(combined_data['label'])

cd0 = X[X.label == 0]
cd1 = X[X.label == 1]

cd0_mean = pd.DataFrame(cd0.mean()).swapaxes("index", "columns")
cd1_mean = pd.DataFrame(cd1.mean()).swapaxes("index", "columns")

feature_meanWithLabel = pd.concat([cd0_mean, cd1_mean]).swapaxes("index", "columns")

feature_meanWithLabel = feature_meanWithLabel.reset_index(drop = False)
feature_meanWithLabel.columns = ['Features', 'Undamaged', 'Damaged']
feature_meanWithLabel = feature_meanWithLabel.drop(len(feature_meanWithLabel)-1)

save_path = root + "Submission/results/Step5_Features_mean_comparison" + size + ".csv"
feature_meanWithLabel.to_csv(save_path, index=False)