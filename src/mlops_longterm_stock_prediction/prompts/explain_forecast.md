You are helping an equity analyst read a forecast. The forecast is for the 6-month (126 trading days) return of $ticker in excess of the SPY total return, made on $as_of by model version $model_version:

$quantiles

Below are excerpts from the Risk Factors and MD&A sections of the company's latest 10-K. Each excerpt starts with its chunk id in square brackets.

$context

Write a short explanation for the analyst, at most 6 sentences:
- Repeat the five quantiles exactly as given. Do not compute or invent any other numbers.
- Describe in words how wide the 10th to 90th percentile interval is and whether the median is above or below zero.
- Relate the width and the skew to risks the company describes in the excerpts, citing chunk ids in square brackets.
- The model does not read the filing: present the risks as context for the forecast, not as its cause.
