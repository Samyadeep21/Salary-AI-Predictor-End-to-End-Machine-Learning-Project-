import numpy as np
import pandas as pd
import matplotlib as plt

np.random.seed(42)

years = np.random.uniform(0.5 , 10 , 100).round(2) #  loc,scale,size    

salaries = (30000 + years * 6000 + np.random.normal(0, 4000, size = 100) ).round(2)

df = pd.DataFrame ( { "yearsExperience":years,"salary":salaries } )

df.to_csv("expeience_salary.csv", index=False)
print("Data saved in File ✅")