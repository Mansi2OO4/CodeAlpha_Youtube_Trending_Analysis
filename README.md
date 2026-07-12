# YouTube Trending Videos Analysis — India

## About This Project
I analyzed a dataset of 37,352 YouTube trending videos from India to find out what makes a video trend — which categories dominate, when creators upload, and whether video titles are positive or negative.
This was built as part of my CodeAlpha Data Analytics Internship.

## What I Did
- Cleaned and explored the dataset using Pandas
- Found patterns in views, likes, and publishing behavior
- Created 11 charts to visualize the findings
- Ran sentiment analysis on 16,721 unique video titles

## Dataset
Downloaded from Kaggle — YouTube Trending Videos Dataset
https://www.kaggle.com/datasets/datasnaek/youtube-new

I used the India specific files — INvideos.csv and IN_category_id.json

## Interesting Things I Found
- Entertainment is by far the most trending category (16,712 videos)
- Gaming videos are few but get the most average views (41 Lakh)
- Most creators upload on Fridays around 2 PM
- 69% of video titles are neutral — creators keep titles descriptive
- News channels use words like "Shocking" which score very negative
- Views and likes are strongly related with a 0.85 correlation

## Tools I Used
- Python
- Pandas and NumPy for data cleaning
- Matplotlib and Seaborn for charts
- TextBlob for sentiment analysis

## Files in This Repo
- eda.py — exploratory data analysis
- visualization.py — all 11 charts
- sentiment_analysis.py — sentiment analysis on titles
- 11 chart images as PNG files
