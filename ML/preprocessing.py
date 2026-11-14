import pandas as pd
import numpy as np
customer_df=pd.read_csv(r"D:\CreditShield2.0\ML\default_of_credit_card_clients.csv")
target="default payment next month"
def preprocess(customer_df):

    print(customer_df.head(5))

    # Removing ID column 

    customer_df=customer_df.drop("ID",axis=1)

    # Dividing Dataset into Features and Target 

    X = customer_df.drop(columns=[target]).apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    y = pd.to_numeric(customer_df[target], errors="coerce")

    # Checking if the variable's are in correct format and index vals

    valid = y.notna() & y.isin([0, 1])
    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].astype(int).reset_index(drop=True)

    # Feature and Target detials
    print(X.head())
    print(y.head())
    print(X.shape)
    print(y.shape)
    print(X.columns)
    print(y.unique())
    print(X.index.equals(y.index))

    # 1. Missing values in each feature
    print("Missing values per column:")
    print(X.isnull().sum())

    # Total missing values
    print("Total missing values:", X.isnull().sum().sum())


    # 2. Target class distribution
    print("\nTarget distribution:")
    print(y.value_counts())


    # 3. Target class percentage distribution
    print("\nTarget percentage distribution:")
    print(y.value_counts(normalize=True) * 100)

    print(X.describe().T)
    
    categorical_columns = [
    "SEX", "EDUCATION", "MARRIAGE",
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6"]

    for col in categorical_columns:
        print(f"\n{col}:")
        print(X[col].value_counts().sort_index())
    return X,y
preprocess(customer_df)
    




