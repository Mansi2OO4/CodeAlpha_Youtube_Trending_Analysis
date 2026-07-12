# TASK 2: Exploratory Data Analysis (EDA)
# Dataset: YouTube Trending Videos - India

# ---Import Libraries---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import warnings
warnings.filterwarnings('ignore')

# ---Load the Dataset---
df = pd.read_csv('INvideos.csv', encoding='latin-1')

# --- First Look at Data ---
print("Shape of dataset (rows, columns):")
print(df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types of each column:")
print(df.dtypes)

# --- Basic Statistics ---
print("\nBasic Statistics:")
print(df[['views', 'likes', 'dislikes', 'comment_count']].describe())

# --- Check Missing Values ---
print("\nMissing values in each column:")
print(df.isnull().sum())

# --- Load Category Names from JSON ---
with open('IN_category_id.json', 'r') as f:
    categories = json.load(f)

# Convert JSON to a simple dictionary {id: category_name}
category_dict = {}
for item in categories['items']:
    category_dict[int(item['id'])] = item['snippet']['title']

# Map category names to the dataframe
df['category_name'] = df['category_id'].map(category_dict)

print("\nCategory names mapped successfully!")
print(df['category_name'].value_counts())

# ---Clean the Data ---

# Convert trending_date to proper date format
df['trending_date'] = pd.to_datetime(df['trending_date'], format='%y.%d.%m')

# Convert publish_time to proper datetime format
df['publish_time'] = pd.to_datetime(df['publish_time'])

# Extract useful features from publish_time
df['publish_hour'] = df['publish_time'].dt.hour
df['publish_day'] = df['publish_time'].dt.day_name()
df['publish_month'] = df['publish_time'].dt.month_name()

# Create engagement ratio (likes + dislikes) / views
df['engagement_rate'] = (df['likes'] + df['dislikes'] + df['comment_count']) / df['views'] * 100

# Calculate like to dislike ratio
df['like_dislike_ratio'] = df['likes'] / (df['dislikes'] + 1)  # +1 to avoid division by zero

print("Data cleaned successfully!")
print("\nNew columns added:")
print(df[['publish_hour', 'publish_day', 'publish_month', 'engagement_rate', 'like_dislike_ratio']].head())

print("\nAt what hour are most videos published?")
print(df['publish_hour'].value_counts().head(5))

print("\nOn which day are most videos published?")
print(df['publish_day'].value_counts())

# --- Top Performers Analysis ---

# Top 10 most viewed videos
print("Top 10 Most Viewed Videos:")
top_views = df[['title', 'channel_title', 'category_name', 'views']].sort_values('views', ascending=False).head(10)
print(top_views.to_string())

# Top 10 most liked videos
print("\nTop 10 Most Liked Videos:")
top_likes = df[['title', 'channel_title', 'category_name', 'likes']].sort_values('likes', ascending=False).head(10)
print(top_likes.to_string())

# Top 10 channels with most trending videos
print("\nTop 10 Channels with Most Trending Videos:")
print(df['channel_title'].value_counts().head(10))

# --- Category wise average views ---
print("\nAverage Views by Category:")
category_views = df.groupby('category_name')['views'].mean().sort_values(ascending=False)
print(category_views)

# --- Correlation Analysis ---
print("\nCorrelation between views, likes, dislikes, comments:")
correlation = df[['views', 'likes', 'dislikes', 'comment_count']].corr()
print(correlation)

# --- Save cleaned data for Task 3 (Visualization) ---
df.to_csv('cleaned_INvideos.csv', index=False)
print("\nCleaned dataset saved as 'cleaned_INvideos.csv'")
print("Task 2 --- EDA Completed!")