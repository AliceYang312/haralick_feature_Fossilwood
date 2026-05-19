import cv2
import os
import random
import mahotas as mt
import pandas as pd

root = 'D:/Capstone/'
def hk_row(path): # for each image, output one row of file/label/hk_mean_features
    image = cv2.imread(path)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hk = mt.features.haralick(gray) # haralick for 4 directions of adjacency
    hk_mean = hk.mean(axis=0) # average over 4-directions
    if 'Undamaged' in path:
        return [path, 0] + list(hk_mean)
    else:
        return [path, 1] + list(hk_mean)


for i in range(1,10):       #splitting the data into train and test for all cut sizes
    damaged = []
    undamaged = []
    size = str(i) + "mm"

    # size='1mm' #choose a size of cuts
    img_path  = root + 'Images\\Cuts\\'+size+'\\'

    for (path, dirs, files) in os.walk(img_path):
        for filename in files:
            if filename.endswith('.jpg'):
                if 'Undamaged' in filename:
                    undamaged.append(img_path + filename)
                else:
                    damaged.append(img_path + filename)
    random.seed(10)
    random.shuffle(undamaged)
    random.shuffle(damaged)

    print("length: ", len(undamaged), len(damaged) )

    # split exactly 2/3 + 1/3 for train and test (maybe necessary for small set?)
    train = undamaged[int(0.33*len(undamaged)):] + damaged[int(0.33*len(damaged)):]
    test  = undamaged[:int(0.33*len(undamaged))] + damaged[:int(0.33*len(damaged))]

    train_row=[]
    test_row=[]

    for i in train: train_row.append(hk_row(i))
    train_hk=pd.DataFrame(train_row, columns=['path', "label"] + mt.features.texture.haralick_labels[0:13])
    save_train_path = img_path + "train" + size + ".csv"
    train_hk.to_csv(save_train_path, index=False)

    for i in test: test_row.append(hk_row(i))
    test_hk=pd.DataFrame(test_row, columns=['path', "label"] + mt.features.texture.haralick_labels[0:13])
    save_test_path = img_path + "test" + size + ".csv"
    test_hk.to_csv(save_test_path, index=False)