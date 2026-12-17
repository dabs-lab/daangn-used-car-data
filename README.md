# Daangn Used-Car Listings Data

This dataset contains preprocessed used-car listings from Daangn Market, a South Korean consumer-to-consumer marketplace. It accompanies the study *Learning to Combine Target Corrections for Multi-Source Transfer Learning in Data-Scarce Used-Car Price Prediction* by Hyeonsu Kim and Hyeonjun Hwang.

The data cover listings posted from March 2022 through May 2026. The collection reference date was May 25, 2026. The study models the last advertised price of listings marked as sold. The status records how the platform labeled the listing, and the price records the advertised amount.

## Data file

| File | Contents | Rows | Columns |
| --- | --- | ---: | ---: |
| `data/daangn_used_car_listings.parquet` | Listings retained after preprocessing, across all recorded listing statuses | 241,745 | 31 |

Preprocessing included deduplication by listing ID, consistency checks on prices, mileage, and model years, and extraction of vehicle-model information from listing names.

## Reproducing the study samples

| Sample | Inclusion rule | Listings | Vehicle models |
| --- | --- | ---: | ---: |
| Preprocessed table | All rows in the Parquet file | 241,745 | |
| Analysis sample | `status == "TRADED"` and a recognized `car_model` | 198,829 | 138 |
| Main experiment sample | Analysis sample restricted to models with at least 60 listings | 198,463 | 122 |

```python
import pandas as pd

listings = pd.read_parquet("data/daangn_used_car_listings.parquet")
analysis = listings.loc[listings["status"].eq("TRADED") & listings["car_model"].notna()]
model_counts = analysis["car_model"].value_counts()
eligible_models = model_counts[model_counts >= 60].index
experiment = analysis.loc[analysis["car_model"].isin(eligible_models)]

assert (len(analysis), analysis["car_model"].nunique()) == (198_829, 138)
assert (len(experiment), experiment["car_model"].nunique()) == (198_463, 122)
```

## Key variables

| Variable | Description |
| --- | --- |
| `car_model` | Vehicle model identified from the listing name |
| `status` | Platform listing status. `TRADED` means marked as sold, `ON_SALE` means for sale, and `RESERVED` means reserved. |
| `price` | Advertised price in units of KRW 10,000 |
| `log_price` | Natural logarithm of one plus the advertised price in units of KRW 10,000 |
| `car_age` | Vehicle age in years |
| `drive_distance` | Recorded mileage in kilometres |
| `published_at` | Listing publication timestamp |

## Data source

The listings were collected from [Daangn Market Cars](https://www.daangn.com/kr/cars/).
