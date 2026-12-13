"""Reference answers for the questions in shop.py, to check the chat's code against.

Run from the samples folder: python shop_answers.py
Kept out of the notebook so that the chat, which is sent the notebook's cells,
does not see them.
"""

import itertools
import json
from collections import Counter

import pandas as pd

orders = pd.read_json("shop_orders.json")
orders["placed_at"] = pd.to_datetime(orders.placed_at)
with open("shop_customers.json") as f:
    customers = pd.json_normalize(json.load(f))

# 1. Orders tagged "express"
print("1.", orders.tags.apply(lambda t: "express" in t).sum())

# 2. Revenue per category; a missing discount is no discount
items = pd.json_normalize(orders.explode("items").dropna(subset=["items"])["items"].tolist())
items["revenue"] = items.qty * items.unit_price * (1 - items.discount.fillna(0))
print("2.", items.groupby("category").revenue.sum().round(2).sort_values(ascending=False).to_dict())

# 3. The pair of tags seen together most often
pairs = Counter(p for t in orders.tags for p in itertools.combinations(sorted(t), 2))
print("3.", pairs.most_common(1))


def at(events, status):
    return next((pd.Timestamp(e["at"]) for e in events if e["status"] == status), pd.NaT)


# 4. Median hours from paid to shipped, over orders that have both
hours = (orders.events.apply(at, status="shipped") - orders.events.apply(at, status="paid")).dt.total_seconds() / 3600
print("4.", hours.median())

# 5. Cancelled after shipping
statuses = orders.events.apply(lambda ev: [e["status"] for e in ev])
late = orders[statuses.apply(lambda s: "cancelled" in s and "shipped" in s)].order_id
print("5.", late.tolist())

# 6. Revenue by customer country
order_items = orders[["order_id", "customer", "items"]].explode("items").dropna(subset=["items"])
flat = pd.json_normalize(order_items["items"].tolist())
flat["customer_id"] = order_items.customer.str["id"].values
flat["revenue"] = flat.qty * flat.unit_price * (1 - flat.discount.fillna(0))
by_country = flat.merge(customers, left_on="customer_id", right_on="id").groupby("address.country").revenue.sum()
print("6.", by_country.round(2).sort_values(ascending=False).to_dict())

# 7. Share of orders with a coupon, per segment
segment = orders.customer.str["segment"]
print("7.", orders.coupon.notna().groupby(segment).mean().round(3).to_dict())

# 8. One flat row per order
totals = flat.groupby(order_items.order_id.values).revenue.sum()
summary = pd.DataFrame({
    "order_id": orders.order_id,
    "customer_id": orders.customer.str["id"],
    "segment": segment,
    "items": orders["items"].str.len(),
    "total": orders.order_id.map(totals).round(2),
    "last_status": statuses.str[-1],
    "shipping_method": orders.shipping.str["method"],
    "shipping_cost": orders.shipping.str["cost"],
})
print("8.", summary.shape, "\n", summary.head(3).to_string())
