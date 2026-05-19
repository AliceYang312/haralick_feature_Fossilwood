import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
# Load your dataset
df_orig = pd.read_csv('error_bar_6mm.csv')
df_aug = pd.read_csv('error_bar_aug.csv')
df_ensemble = pd.read_csv('error_bar_ensemble.csv')
# Unique classifiers and blur sizes
classifiers = df_orig['classifier'].unique()
blur_sizes = df_orig['size'].unique()
# Conversion factor from pixels to mm
pixel_to_mm = 0.006

#Set subplots parameter
rows=1
columns=3

x_label_size=15
y_label_size=15
legend_style='bold'
legend_size=12
legend_loc='best'
y_upperlim=0.91
y_lowerlim=0.43
y_ticks_arr = np.arange(0.4, 0.9, 0.05)
title_size=18
title_font='bold'
# Create subplots for each part (A, B, and C)
fig, (ax1, ax2, ax3) = plt.subplots(rows, columns, figsize=(18, 6))
#Set x-axis and y-axis range

# Offset value for each classifier to avoid overlap
offset = 0.15
n_classifiers = len(classifiers)
# Plot each classifier with error bars for Subplot A
for i, clf in enumerate(classifiers):
    clf_data = df_orig[df_orig['classifier'] == clf]
    ax1.errorbar((clf_data['size'] + i * offset - (n_classifiers - 1) * offset / 2) * pixel_to_mm, clf_data['accuracy'], yerr=clf_data['std'], label=clf)
ax1.set_xlabel("Blur Size (mm)" , fontsize=x_label_size)
ax1.set_ylabel("Model Accuracy" , fontsize=y_label_size)
ax1.legend(loc=legend_loc, prop={'weight': legend_style, 'size': legend_size})
ax1.set_ylim(y_lowerlim,y_upperlim)
ax1.set_yticks(y_ticks_arr)  # Set y-axis ticks
ax1.grid(True)  # Add grid lines
ax1.set_title("A", fontweight=title_font, fontsize=title_size)

# Plot each classifier with error bars for Subplot B
for i, clf in enumerate(classifiers):
    clf_data = df_aug[df_aug['classifier'] == clf]
    ax2.errorbar((clf_data['size']+ i * offset - (n_classifiers - 1) * offset / 2) * pixel_to_mm, clf_data['accuracy'], yerr=clf_data['std'], label=clf)
ax2.set_xlabel("Blur Size (mm)" , fontsize=x_label_size)
ax2.set_ylabel("Model Accuracy" , fontsize=y_label_size)
ax2.legend(loc=legend_loc,prop={'weight': legend_style, 'size': legend_size})
ax2.set_ylim(y_lowerlim, y_upperlim)
ax2.set_yticks(y_ticks_arr)  # Set y-axis ticks
ax2.grid(True)  # Add grid lines
ax2.set_title("B", fontweight=title_font, fontsize=title_size)

# Ensemble plot for Subplot C
# Assuming "ensemble" is a specific classifier in the dataset
ax3.errorbar(df_ensemble['size']* pixel_to_mm, df_ensemble['accuracy'], yerr=df_ensemble['std'], label='ensemble')
ax3.set_xlabel("Blur Size (mm)" , fontsize=x_label_size)
ax3.set_ylabel("Model Accuracy" , fontsize=y_label_size)
ax3.legend(loc=legend_loc,prop={'weight': legend_style, 'size': legend_size})
ax3.set_ylim(y_lowerlim,y_upperlim)
ax3.set_yticks(y_ticks_arr)  # Set y-axis ticks
ax3.grid(True)  # Add grid lines
ax3.set_title("C", fontweight=title_font, fontsize=title_size)

# Adjust layout and display the plot
plt.tight_layout()
plt.show()