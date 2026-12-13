# %% Load: nested JSON, as an API or a document store hands it out
import json

import pandas as pd

# One row per order. `customer` and `shipping` hold dicts; `items`, `tags` and
# `events` hold lists (items and events are lists of dicts); `note` is
# missing from most orders, `coupon` is often None.
orders = pd.read_json("shop_orders.json")
orders["placed_at"] = pd.to_datetime(orders.placed_at)

# Customers, flattened: address.city, address.country, address.zip become columns.
with open("shop_customers.json") as f:
    customers = pd.json_normalize(json.load(f))

# %% Look
orders.head()

# %% Ask the chat (F6)
# Questions to try, from easy to hard; reference answers are in shop_answers.py
# (kept out of this notebook, so the chat does not see them):
#
# 1. How many orders have the tag "express"?
# 2. Revenue per product category: qty × unit_price, less the item's discount.
# 3. Which two tags appear together most often?
# 4. Median hours from "paid" to "shipped".
# 5. Which orders were cancelled after they had shipped?
# 6. Revenue by customer country (orders → customers by customer id).
# 7. Share of orders with a coupon, per customer segment.
# 8. One row per order, flat: order_id, customer id, segment, number of items,
#    order total, last status, shipping method and cost.
