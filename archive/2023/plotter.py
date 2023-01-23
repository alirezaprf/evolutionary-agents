import pandas as pd
import matplotlib.pyplot as plt



df = pd.read_csv("./helicopter.txt" , names=["min_fit" ,'max_fit' ,"avg_fit"])


df.plot()
plt.show()