# EDA Report

Dataset: `data/raw/Base.csv`

Rows: **1,000,000** | Fraud(1): **11,029** | Legit(0): **988,971** | Fraud rate: **1.103%**

## Temporal Behavior

The project uses a strict temporal split: train months 0-5, validation month 6, test month 7.

Figure: `reports/figures/fraud_rate_by_month.png`


Month table:

|   month |   fraud_rate |   n_rows |   n_fraud |
|--------:|-------------:|---------:|----------:|
|       0 |   0.0113259  |   132440 |      1500 |
|       1 |   0.00938724 |   127620 |      1198 |
|       2 |   0.00874587 |   136979 |      1198 |
|       3 |   0.00922245 |   150936 |      1392 |
|       4 |   0.0113712  |   127691 |      1452 |
|       5 |   0.011825   |   119323 |      1411 |
|       6 |   0.0134051  |   108168 |      1450 |
|       7 |   0.0147455  |    96843 |      1428 |


## Missingness

Some fields use `-1` as a sentinel for missing. Below are the rates.

### Sentinel (-1) rates

|                              |   sentinel_-1_rate |
|:-----------------------------|-------------------:|
| prev_address_months_count    |           0.71292  |
| bank_months_count            |           0.253635 |
| current_address_months_count |           0.004254 |
| session_length_in_minutes    |           0.002015 |
| credit_risk_score            |           0.000488 |
| device_distinct_emails_8w    |           0.000359 |


### NA rates

|                                  |   na_rate |
|:---------------------------------|----------:|
| fraud_bool                       |         0 |
| income                           |         0 |
| device_fraud_count               |         0 |
| device_distinct_emails_8w        |         0 |
| keep_alive_session               |         0 |
| device_os                        |         0 |
| session_length_in_minutes        |         0 |
| source                           |         0 |
| foreign_request                  |         0 |
| proposed_credit_limit            |         0 |
| has_other_cards                  |         0 |
| bank_months_count                |         0 |
| phone_mobile_valid               |         0 |
| phone_home_valid                 |         0 |
| housing_status                   |         0 |
| email_is_free                    |         0 |
| credit_risk_score                |         0 |
| employment_status                |         0 |
| date_of_birth_distinct_emails_4w |         0 |
| bank_branch_count_8w             |         0 |


## Quick Univariate Signals

Top numeric fields by absolute mean difference between fraud=1 and fraud=0.

Figure: `reports/figures/top_mean_differences.png`

|                                  |   mean_diff |
|:---------------------------------|------------:|
| velocity_6h                      | -486.752    |
| proposed_credit_limit            |  321.684    |
| velocity_24h                     | -158.39     |
| velocity_4w                      | -101.6      |
| bank_branch_count_8w             |  -50.9473   |
| zip_count_4w                     |   50.1728   |
| credit_risk_score                |   47.0555   |
| current_address_months_count     |   28.2993   |
| prev_address_months_count        |   22.9034   |
| customer_age                     |    7.24952  |
| intended_balcon_amount           |   -4.7519   |
| bank_months_count                |    2.52299  |
| date_of_birth_distinct_emails_4w |   -2.08333  |
| session_length_in_minutes        |    0.690028 |
| month                            |    0.280381 |


## Feature Distributions

- `reports/figures/dist_income.png`
- `reports/figures/dist_name_email_similarity.png`
- `reports/figures/dist_velocity_6h.png`
- `reports/figures/dist_velocity_24h.png`
- `reports/figures/dist_velocity_4w.png`
- `reports/figures/dist_credit_risk_score.png`
- `reports/figures/dist_proposed_credit_limit.png`
- `reports/figures/dist_session_length_in_minutes.png`