# Freight rate prediction

This is my solution for the Spotter Machine Learning Engineer assessment. We get 48,000 truck loads from January to October 2025 with their prices, and we have to predict the price of 12,000 loads in November and December.

My final model is wrong by about **3.59% ($83)** on average when it is trained on past months and tested on the next two.

One thing to know about this number: the model never sees any price from the test months, but it does see the daily market index for those months. Spotter gives us that index for November and December also, so my test matches the task. It is not a forecast made only from what was known in October. In real life the market index would have to be predicted first, and the error would probably be higher.

The model is not XGBoost. It is a simple model that adds up the things that make a price go up or down, and I will explain below why it won.

I built this together with Claude Code. I also looked at what other people did for this same assessment. I have written about both honestly below.

If you want to see it with charts, open the [walkthrough notebook in Google Colab](https://colab.research.google.com/github/NeetigyaShah/freight-rate-prediction/blob/main/walkthrough.ipynb). Everything is already there, so you do not have to run anything.

## How to run it

```bash
python -m pip install -r requirements.txt
python predict.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

`predict.py` takes less than a minute. It cleans the data, trains the model and writes all the predictions.

If you want to check my numbers, run `python backtest.py`. It takes about 10 minutes.

## How I worked on this

My way of solving anything is to break it into small pieces, finish one piece, test it, and then go to the next one. I did the same here.

I gave the direction and asked the questions. Claude Code wrote the code and ran the experiments. Then I looked at the results and we decided what to keep and what to throw away.

These are the ideas we went through:

1. **What is `quote_signal`?** This column is not explained anywhere. At first it looks amazing, because in some months it is almost the price per mile. But in other months it goes the opposite way, and in August it means nothing. I did not want a model that depends on a column like that, so I removed it.
2. **See the bad data first.** Before cleaning anything I wanted to see what the bad rows look like. 677 prices are clearly wrong, some are 5 times too high and some are 5 times too low. Some weights are negative and some are missing.
3. **Maybe fuel cost explains the rising prices.** We downloaded the weekly diesel prices for each region. It did not help.
4. **Maybe holidays matter.** We tested that also. No difference.
5. **Maybe weather matters.** Storms do change truck prices in real life, so we took daily snow, rain, wind and temperature for all 72 cities. On heavy snow days the prices in this data were normal. No help again.
6. **Which model should I use?** I asked Claude Code to go through Reddit threads and research papers, and then we tested the popular models on the same loads.

Most of these ideas failed, and I think that is fine. The code for these tests is in `backtest.py`, so you can see them fail too.

![Prices that are clearly wrong](outputs/bad_prices.png)

## I looked at what other people did

This assessment is public, and many people have put their solutions on GitHub. I wanted to know what works, what is common in all of them and how I can do better. So I used Claude Code to go through the write-ups of 327 of them. We did this before finalising the model, so they did influence me.

I did not copy any code or predictions. But I want to be clear about what I learned from there:

- The best ones test on future months and do not split the data at random.
- They leave out the wrong prices while training.
- They handle the rising price separately and do not expect a tree model to learn it.

The closest one to mine is by [HusnainTorch](https://github.com/HusnainTorch/spotter-freight-rate-ml). We both use a linear model with a climb at the end of each quarter, market jumps and small adjustments for each city and route. The work by [rohitsinghnaruka](https://github.com/rohitsinghnaruka/spotter-assessment) and [TayyabMuhammad5](https://github.com/TayyabMuhammad5/Freight-Rate-ML) is also very good. If you like my solution, please look at theirs too.

So I will not say that my model is a completely new idea. What I added is the weather test, which I did not find in any other write-up, and a model where the data itself decides how much to trust each city and route.

## Why I did not choose XGBoost

Most of the write-ups mention XGBoost, LightGBM or something similar, and our own first test was also a tree model. For most table data it is a very good choice.

The problem here is that prices keep rising through the year. A tree model learns from the prices it has already seen. It cannot say "prices are going up, so November will be higher than anything I have seen". It stays near the old prices and falls behind.

My model learns the rise itself, which is about 7% a year. So when it goes into a new month it continues the rise. It also learns that prices climb in the last five weeks of each quarter and then drop back.

I did not want to just believe this, so we tested it. Every model was trained on the past and had to predict the next two months, three times. All of them, except the typical price per mile, got the same market index for the test months.

| Model | Average error, all loads | Average error, normal loads |
|---|---|---|
| Typical price per mile | 6.99% ($160.07) | 4.70% ($106.80) |
| XGBoost | 5.54% ($131.98) | 3.26% ($78.44) |
| LightGBM | 5.57% ($132.62) | 3.29% ($79.08) |
| CatBoost | 5.58% ($132.76) | 3.30% ($79.25) |
| Random forest | 5.50% ($130.69) | 3.22% ($77.12) |
| Neural network | 5.38% ($126.84) | 3.08% ($73.25) |
| XGBoost, also given the date | 4.40% ($102.65) | 2.05% ($48.75) |
| Linear model + LightGBM | 3.71% ($85.72) | 1.34% ($31.59) |
| **My final model** | **3.59% ($83.16)** | **1.22% ($29.00)** |

To be fair to XGBoost, I also gave it the date. It got better but it still could not catch up. I also tried adding LightGBM on top of my final model. It changed almost nothing, so I kept the simple one.

**What is a normal load?** About 1.4% of the prices in the data are wrong, and no model can guess those. The main score counts all loads. The normal column leaves out loads where the real price is less than about 0.7 times or more than about 1.4 times my prediction. This is my own rule, because the data does not tell us which prices are wrong. A separate LightGBM model picked exactly the same loads, so the rule does not favour my model.

## How the model works

It is a linear mixed-effects model on the logarithm of the price. In simple words, every part changes the price by some percent, and the model adds these parts together:

- **Distance, truck type and weight.** Weight matters most around 30,000 pounds and very little for light loads.
- **The market index.** Normal movement and sudden jumps are treated separately.
- **Time.** The yearly rise and the climb at the end of each quarter.
- **City and route.** If a route has only a few loads, the model does not trust them fully and stays close to the average.

Eight cities in the final file never appear in the training data. For those the model uses their place on the map. I tested this by hiding cities from training, and the error went from 3.69% to 3.91%.

## December

This is the price for one fixed load from Lexington to Fort Wayne. It goes from $842 on 1 December to $887 on 31 December.

![December prediction](outputs/december_range.png)

## What I am not sure about

- The climb at the end of the quarter happened in March, June and September. I am assuming it will happen in December also. If it does not, the price on 31 December would be about $864.
- I looked at all ten months before deciding the final model, so my test on September and October is not completely untouched.
- The market level for the test months and for December comes from the files we were given. To find a sudden market jump, the code also looks at the index for up to six days after it. In real life we would not have those days yet.
- On accuracy, the top solutions are basically tied. On all loads HusnainTorch reports 3.65% and I get 3.59%. Our tests may not be exactly the same, so I would not call that a win.

I am not a perfect engineer and I still have a lot to learn. But this project taught me that the popular model is not always the right one, and that testing an idea and throwing it away is also progress.

## What is in this repository

- `freight/data.py` cleans the data and studies the market
- `freight/model.py` is the model
- `predict.py` makes the final predictions
- `backtest.py` has all the model tests, and the diesel, holiday, weather and `quote_signal` tests
- `validation_predictions.csv` has the 12,000 predictions
- `walkthrough.ipynb` explains the whole project with charts
- `report.docx` is the report
- `data/clean/` has the cleaned data, and the original data is not changed

The load data and `score.py` were given by Spotter. Diesel prices are from the U.S. Energy Information Administration. Weather is from [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0).
