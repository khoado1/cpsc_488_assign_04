import os
import pandas as pd
import utils

train_df, val_df, test_df = utils.load_datasets(utils.path_dataset())
all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

# 1. See how many headlines each of your top-10 companies has
print(all_df["symbol"].value_counts())

# 2. Pick one company
COMPANY = "AAPL"   # change to your pick
co = all_df[all_df["symbol"] == COMPANY].copy()

# 3. Spread the picks over time and over scores, so the graph has
#    good news, bad news and events that link to each other
co["year"] = pd.to_datetime(co["date"]).dt.year
picked = (co.groupby("year", group_keys=False)
            .apply(lambda g: g.sample(min(len(g), 2), random_state=42))
            .head(15))

os.makedirs("results", exist_ok=True)
picked.to_csv("results/kg_articles.csv", index=False)
print(picked[["date", "headline", "IIS"]])