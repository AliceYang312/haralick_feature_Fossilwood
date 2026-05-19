import itertools
import pandas as pd
from sklearn.linear_model import LogisticRegression
import re
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, precision_score
import warnings
warnings.filterwarnings("ignore")

root = 'D:/Capstone/'
#######################
#Part 1. Defining helper functions
#######################

def processSubset(feature_set, X, y, X_test, y_test):
    clfs = {'lr': LogisticRegression()}
    pipe_clfs = {'lr': Pipeline([('StandardScaler', StandardScaler()),
                                 ('clf', LogisticRegression())])}

    param_grids = {}
    param_grids['lr'] = {'clf__random_state': [0],
                         'clf__max_iter': [5000],
                         'clf__solver': ['newton-cg', 'liblinear', 'saga'],
                         'clf__C': [10 ** i for i in range(2, 4)]}

    clfs_refit = {}  # save the best setting for each classifier for refitting

    # For each classifier
    gs = GridSearchCV(estimator=pipe_clfs['lr'],
                      param_grid=param_grids['lr'],
                      scoring='balanced_accuracy',
                      n_jobs=1,
                      # iid=False,
                      cv=StratifiedKFold(n_splits=5,
                                         shuffle=True,
                                         random_state=0))
    gs = gs.fit(X[list(feature_set)], y)

    param_list = []
    clf = str(clfs['lr']).split('(')[0]

    for i in gs.best_params_.keys():

        if re.sub('-', "", str(gs.best_params_[i])).isalpha():
            opt = i.split('__')[1] + '=' + '\"' + str(gs.best_params_[i]) + '\"'
        else:
            opt = i.split('__')[1] + '=' + str(gs.best_params_[i])
        param_list.append(opt)

    option = re.sub(r"(['\[\]])", r"", str(param_list))

    clfs_refit['lr'] = clf + '(' + option + ')'

    pipe_clfs_refit = {}

    pipe_clfs_refit['lr'] = Pipeline([('StandardScaler', StandardScaler()), (
    'clf', eval(clfs_refit['lr']))])

    model = pipe_clfs_refit['lr'].fit(X[list(feature_set)], y)

    test_x = X_test[list(feature_set)]

    acc = ['lr']
    # model = pickle.load(open('./models_test/'+ 'lr' +'.pkl', 'rb'))
    y_pred = model.predict(test_x.values)
    acc.append(accuracy_score(y_test.values, y_pred))
    acc.append(precision_score(y_test.values, y_pred))
    acc.append(f1_score(y_test.values, y_pred))

    return {"model":feature_set, "accuracy_score":acc[1], "precision_score":acc[2], "f1_score":acc[3]}

def getBest(k):

    results = []

    for combo in itertools.combinations(X.columns, k):
        results.append(processSubset(combo, X, y, X_test, y_test))

    # Wrap everything up in a nice dataframe
    models = pd.DataFrame(results)

    # Choose the model with the highest RSS
    best_model = models.loc[models['accuracy_score'].argmax()]

    # Return the best model, along with some other useful information about the model
    return best_model


#######################
#Part 2. Running Features selection using itertools for 3mm cut size dataset
#######################

size='3mm'
col_names = ["V" + str(i) for i in range(1, 14) ] # starting from 1 for haralick features

train_path = root + 'Images/Cuts/'+size+'/'+"train"+size+".csv"
train_df = pd.read_csv(train_path, header=0, names = ['path', 'label'] + col_names)

test_path = root + 'Images/Cuts/'+size+'/'+"test"+size+".csv"
test_df = pd.read_csv(test_path, header=0, names = ['path', 'label'] + col_names)

selected_features = ['label', 'V1', 'V5', 'V6', 'V8', 'V9', 'V13']

train_df_new = train_df[selected_features]
test_df_new = test_df[selected_features]

X = train_df_new[train_df_new.columns[1:]]
y = train_df_new['label']

X_test = test_df_new[test_df_new.columns[1:]]
y_test = test_df_new['label']

final_result = []
print('Finding the best models for 3mm cut size dataset')
for i in range(1, len(selected_features)):
    op = getBest(i)
    final_result.append(op)

result_df = pd.DataFrame(final_result)

# save_path = './Images/Cuts/'+size+'/'+"results"+size+".csv"
save_path = root + 'Submission/results/'+'Step3_LR_'+size+'_bestMods.csv'
result_df.to_csv(save_path, index=False)

print(result_df)
print('-'*50, '\n')

#######################
#Part 3. Running the above analysis for all cut sizes
#######################

feature_set = pd.read_csv(root + 'Submission/results/Step2_best_features_logit.csv')

best_models_allSizes = []

for i in range(1,10):
    size = str(i)+'mm'
    col_names = ["V" + str(i) for i in range(1, 14)]  # starting from 1 for haralick features

    train_path = root + 'Images/Cuts/' + size + '/' + "train" + size + ".csv"
    train_df = pd.read_csv(train_path, header=0, names=['path', 'label'] + col_names)

    test_path = root + 'Images/Cuts/' + size + '/' + "test" + size + ".csv"
    test_df = pd.read_csv(test_path, header=0, names=['path', 'label'] + col_names)

    selected_features = [re.sub(r"(['\[\]\,])", r"", ele) for ele in feature_set.features[i-1].split()]
    print(size, selected_features)

    train_df_new = train_df[selected_features]
    test_df_new = test_df[selected_features]

    X = train_df_new[train_df_new.columns[1:]]
    y = train_df_new['label']

    X_test = test_df_new[test_df_new.columns[1:]]
    y_test = test_df_new['label']

    final_result = []
    for j in range(1, len(selected_features)):
        op = getBest(j)
        final_result.append(op)

    result_df = pd.DataFrame(final_result)

    bestMod_cutSize = result_df[result_df.accuracy_score == result_df.accuracy_score.max()].reset_index(drop = True)
    print("Best model: \n", bestMod_cutSize)
    best_models_allSizes.append(bestMod_cutSize)
    print('-'*50, '\n')

allSizes_bestMods = pd.concat(best_models_allSizes)
size_list = [str(i)+'mm' for i in range(1,10)]

allSizes_bestMods["Cut Size"] = size_list
allSizes_bestMods = allSizes_bestMods.reset_index(drop = True)

save_path = root + 'Submission/results/Step3_LR_allSizes_bestMods.csv'
allSizes_bestMods.to_csv(save_path, index=False)