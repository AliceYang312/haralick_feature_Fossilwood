import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

def grouped_barplot(df, cat,subcat, val , err):
    u = df[cat].unique()
    x = np.arange(len(u))
    subx = df[subcat].unique()
    offsets = (np.arange(len(subx)) - np.arange(len(subx)).mean())/(len(subx)+1.)
    width= 0.1
    for i,gr in enumerate(subx):
        dfg = df[df[subcat] == gr]
        plt.bar(x+offsets[i], dfg[val].values, width=width, 
                label="{}".format(gr), yerr=dfg[err].values)
    
    plt.xlabel(cat, fontsize = 16)      
    plt.ylabel(val, fontsize = 16)
    plt.xticks(x, u, fontsize = 14)
    plt.yticks(fontsize = 14)
    plt.legend()
    plt.grid()
    plt.savefig("/Users/rakshitheleti/Desktop/Figures/Updated_Bar.svg")     
    plt.savefig("/Users/rakshitheleti/Desktop/Figures/Updated_Bar.png")
    plt.show()

fig = plt.gcf()
fig.set_size_inches(18.5, 10.5)

ax = plt.axes()
ax.set_facecolor("gainsboro")

cat = "Size"
subcat = "Classifier"
val = "Average"
err = "std_error"


# call the function with df from the question

grouped_barplot(df, cat, subcat, val, err)