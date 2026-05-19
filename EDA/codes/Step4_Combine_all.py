import itertools
import pandas as pd
import re
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost.sklearn import XGBClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from lightgbm import LGBMClassifier
import warnings
warnings.filterwarnings("ignore")

root = 'D:/Capstone/'
## 6mm cut size dataset is used here for all the analysis

size='6mm'
col_names = [ "V" + str(i) for i in range(1, 14) ] # starting from 1 for haralick features

train_path = root + 'Images/Cuts/'+size+'/'+"train"+size+".csv"
train_df = pd.read_csv(train_path, header=0, names = ['path', 'label'] + col_names)

test_path = root + 'Images/Cuts/'+size+'/'+"test"+size+".csv"
test_df = pd.read_csv(test_path, header=0, names = ['path', 'label'] + col_names)

selected_features = ['label', 'V3', 'V5', 'V6', 'V8', 'V9', 'V13']

train_df_new = train_df[selected_features]
test_df_new = test_df[selected_features]

X = train_df_new[train_df_new.columns[1:]]
y = train_df_new['label']

X_test = test_df_new[test_df_new.columns[1:]]
y_test = test_df_new['label']

## Define dictionary of parameters for all classifiers

clfs = {
    'knn': KNeighborsClassifier(),
		'dt': DecisionTreeClassifier(),
		'gnb': GaussianNB(),
		'svc': SVC(),
		'lr': LogisticRegression(),
    'xgb': XGBClassifier(),
    'lgb': LGBMClassifier()
        }


pipe_clfs = {}

for name, clf in clfs.items():
    pipe_clfs[name] = Pipeline([('StandardScaler', StandardScaler()),
                                ('clf', clf)])

param_grids = {}

# Model_1 = K-NearestNeighbor (knn)
param_grids['knn'] = {'clf__n_neighbors': [1, 2, 3, 4, 5] }

# Model_2 = DecisionTree (dt)
param_grids['dt']  = {'clf__random_state': [0],
                      'clf__min_samples_split': [2, 5, 8],
                      'clf__min_samples_leaf': [1, 2, 3] }

# Model_3 = GaussianNaiveBayes
param_grids['gnb'] = {'clf__var_smoothing': [10 ** i for i in range(-14, -11)] }

# Model_4 = RandomForest (rf)
param_grids['rf']  = {'clf__random_state': [0],
                      'clf__n_estimators': [50, 100, 500],
                      'clf__min_samples_split': [2, 3, 4],
                      'clf__min_samples_leaf': [1, 2, 3] }

# Model_5 = SupportVectorMachine (svc)
param_grids['svc'] = {'clf__random_state': [0],
                      'clf__C': [10 ** i for i in range(2, 4)],
                      'clf__gamma': ['auto', 'scale'] }

# Model_6 = LinearRegression (lr)
# Taken out [..., 'lbfgs', 'sag', ...]
param_grids['lr']  = {'clf__random_state': [0],
                      'clf__max_iter': [5000],
                      'clf__solver': ['newton-cg', 'liblinear', 'saga'],
                      'clf__C': [10 ** i for i in range(2, 4)] }

# Model_7 = XGBoost (xgb) Extreme Gradient Boosting
param_grids['xgb'] = {'clf__seed': [0],
                      'clf__use_label_encoder': [False],
                      'clf__eval_metric': ['rmse'],
                      'clf__learning_rate': [0.2, 0.5, 0.8],
                      'clf__gamma': [0, 1] }

# Model_8 = LGBoost (lbh) Light Gradient Boosting
param_grids['lgb'] = {'clf__seed': [0],
                      'clf__max_bin': [63, 127],
                      'clf__num_leaves': [7, 15] }

##------------------------------------------------------------------

def processSubset(feature_set, X, y, X_test, y_test, classifier_name):

    clfs_refit = {}  # save the best setting for each classifier for refitting

    # For each classifier
    gs = GridSearchCV(estimator=pipe_clfs[classifier_name],
                      param_grid=param_grids[classifier_name],
                      scoring='balanced_accuracy',
                      n_jobs=1,
                      # iid=False,
                      cv=StratifiedKFold(n_splits=5,
                                         shuffle=True,
                                         random_state=0))
    gs = gs.fit(X[list(feature_set)], y)

    param_list = []
    clf = str(clfs[classifier_name]).split('(')[0]

    for i in gs.best_params_.keys():

        if re.sub('-', "", str(gs.best_params_[i])).isalpha():
            opt = i.split('__')[1] + '=' + '\"' + str(gs.best_params_[i]) + '\"'
        else:
            opt = i.split('__')[1] + '=' + str(gs.best_params_[i])
        param_list.append(opt)

    option = re.sub(r"(['\[\]])", r"", str(param_list))

    clfs_refit[classifier_name] = clf + '(' + option + ')'

    pipe_clfs_refit = {}

    pipe_clfs_refit[classifier_name] = Pipeline([('StandardScaler', StandardScaler()), (
    'clf', eval(clfs_refit[classifier_name]))])

    model = pipe_clfs_refit[classifier_name].fit(X[list(feature_set)], y)

    test_x = X_test[list(feature_set)]


    acc = [classifier_name]

    y_pred = model.predict(test_x.values)
    acc.append(accuracy_score(y_test.values, y_pred))
    acc.append(precision_score(y_test.values, y_pred))
    acc.append(f1_score(y_test.values, y_pred))

    return {"model":feature_set, "accuracy_score":acc[1], "precision_score":acc[2], "f1_score":acc[3]}

def getBest(k, classifier_name):

    results = []

    for combo in itertools.combinations(X.columns, k):
        results.append(processSubset(combo, X, y, X_test, y_test, classifier_name))

    # Wrap everything up in a nice dataframe
    models = pd.DataFrame(results)

    # Choose the model with the highest RSS
    best_model = models.loc[models['accuracy_score'].argmax()]

    # Return the best model, along with some other useful information about the model
    return best_model

##_________________________________________________

final_result = []

for name in pipe_clfs.keys():
    temp_result = []
    print(name)
    for i in range(1, len(selected_features)):
        print(i)
        op = getBest(i, name)
        temp_result.append(op)
    temp_result_df = pd.DataFrame(temp_result)
    best_model = temp_result_df[temp_result_df.accuracy_score == temp_result_df.accuracy_score.max()]
    final_result.append(best_model)

best_models_list = []
for i in range(len(final_result)):
    clf_best = final_result[i]
    clf_best = clf_best.reset_index(drop = True)
    best_models_list.append(clf_best.head(1))

result_df = pd.concat(best_models_list)
clfs_List = list(clfs.keys())
result_df["Classifier"] = clfs_List
result_df = result_df.reset_index(drop = True)

save_path = root + 'Submission/results/Step4_all_classifiers_results_' + size + '.csv'
result_df.to_csv(save_path, index=False)

print(result_df)

