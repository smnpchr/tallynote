# %% Load
import pandas as pd

orders = pd.read_csv("orders.csv", parse_dates=["order date"])
customers = pd.read_csv("customers.csv")

# %% Join
joined = orders.merge(customers, on="customer_id")
joined.head()

# %% Explore
joined.groupby("country")["amount"].sum()
