import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import matplotlib.patches as mpatches
import re
 
root = 'D:/Capstone/'
 
for i in range(1,10):
    size = str(i) + "mm"

    col_names = ["V" + str(i) for i in range(1, 14)]  # starting from 1 for haralick features
    train_path = root + 'Images/Cuts/' + size + '/' + "train" + size + ".csv"
    train_df = pd.read_csv(train_path)
    Feature_names = list(train_df.columns)

    test_path = root + 'Images/Cuts/' + size + '/' + "test" + size + ".csv"
    test_df = pd.read_csv(test_path)

    combined_data = pd.concat([train_df, test_df])

    X = combined_data[combined_data.columns[2:]]
    scale = StandardScaler()
    X = scale.fit_transform(X)
    X = pd.DataFrame(X, columns=col_names)

    X['label'] = list(combined_data['label'])

    X0 = X[X.label == 0]
    X1 = X[X.label == 1]

    best_feature_set = pd.read_csv(root + 'Submission/results/Step3_LR_allSizes_bestMods.csv')

    selected_features = [int(re.sub(r"(['\[\]\,\(\)a-zA-Z])", r"", ele)) for ele in best_feature_set.model[int(size[0]) - 1].split()[:]]

    #_____________________________
    rows = 4
    columns = 4
    fig, axes = plt.subplots(rows, columns, figsize=(20, 14))
    fig.suptitle("Histogram comparison between Damaged and Undamaged specimens using Haralick "
                 "features for " + size + " cut size", fontsize=18)

    for i in range(13):
        ro = i//rows
        col = i%columns
        ax = axes[ro, col]
        var = "V"+str(i+1)
        if i+1 in selected_features:
            ax.set_facecolor('pink')
        sns.kdeplot(ax=axes[ro, col], data=X0[var], color = 'blue').set(title = Feature_names[i + 2])
        sns.kdeplot(ax=axes[ro, col], data=X1[var], color = 'red').set(title = Feature_names[i + 2])

    for i in range(13,16):
        axes.flat[i].axis('off')

    blue_patch = mpatches.Patch(color='blue', label='Undamaged')
    red_patch = mpatches.Patch(color='red', label='Damaged')

    axes[3][3].text(0.7, 0, 'Significant features are \n highlighted with \n pink background.', horizontalalignment='center', verticalalignment='center',
                    transform=axes[3][3].transAxes, fontsize=15)


    plt.legend(handles=[red_patch, blue_patch], handlelength = 2, fontsize = 15)

    fig.tight_layout()
    plt.savefig(root + "Submission/histogram_plots/Histograms for " + size + " cut size.png")

plt.show()
