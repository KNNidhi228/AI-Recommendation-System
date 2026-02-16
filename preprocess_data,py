import pandas as pd
import numpy as np

def preprocess_data():
 data = pd.read_csv("clean_data.csv")
 data['ProdID'] = data['ProdID'].replace('-2147483648', np.nan)
 data["User's ID"] = data["User's ID"].replace('-2147483648', np.nan)

 data = data.dropna(subset=["User's ID"])
 data["User's ID"] = data["User's ID"].astype('int64')

 data = data.dropna(subset=['ProdID'])
 data['ProdID'] = data['ProdID'].astype('int64')

 data['Review Count'] = data['Review Count'].astype('int64')

 data['Category'] = data['Category'].fillna('')
 data['Brand'] = data['Brand'].fillna('')
 data['Description'] = data['Description'].fillna('')
 data['Tags'] = data['Tags'].fillna('')

#cleaning the image data
 data['ImageURL'] = data['ImageURL'].astype(str).str.replace('|', '', regex=False)
 data.reset_index(drop=True, inplace=True)

 return data 

if __name__=="__main__":
    cleaned = preprocess_data()
    print(cleaned.head())
    print(cleaned['ImageURL'].head())