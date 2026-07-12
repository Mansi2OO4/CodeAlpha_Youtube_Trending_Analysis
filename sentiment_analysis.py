# TASK 4: Sentiment Analysis
# Dataset: YouTube Trending Videos - India
# Analyzing sentiment of video titles

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
import warnings
warnings.filterwarnings('ignore')

# Load cleaned dataset
df = pd.read_csv('cleaned_INvideos.csv')

# Analyzing sentiment of video titles
# Remove duplicate titles for cleaner analysis
df_unique = df.drop_duplicates(subset='title').reset_index(drop=True)

print(f"Total unique video titles: {len(df_unique)}")
print("\nSample titles:")
print(df_unique['title'].head(10).to_string())

# --- Clean Titles & Run Sentiment Analysis ---

def clean_title(title):
    # Keep only english characters, numbers, spaces
    cleaned = ''.join(char for char in str(title) if ord(char) < 128)
    return cleaned.strip()

def get_sentiment(title):
    analysis = TextBlob(str(title))
    polarity = analysis.sentiment.polarity
    # polarity is between -1 (very negative) to +1 (very positive)
    if polarity > 0.1:
        return 'Positive'
    elif polarity < -0.1:
        return 'Negative'
    else:
        return 'Neutral'

def get_polarity_score(title):
    analysis = TextBlob(str(title))
    return analysis.sentiment.polarity

# Apply cleaning
df_unique['clean_title'] = df_unique['title'].apply(clean_title)

# Apply sentiment analysis
print("Running sentiment analysis on 16,721 titles...")
df_unique['sentiment'] = df_unique['clean_title'].apply(get_sentiment)
df_unique['polarity_score'] = df_unique['clean_title'].apply(get_polarity_score)

print("✅ Sentiment analysis complete!\n")

# Overall sentiment distribution
print("Overall Sentiment Distribution:")
print(df_unique['sentiment'].value_counts())
print("\nPercentage:")
print(df_unique['sentiment'].value_counts(normalize=True).mul(100).round(2).astype(str) + '%')

# --- Sentiment by Category ---
# Merge sentiment back to original df to get category info
df_merged = df[['title', 'category_name', 'views', 'likes']].drop_duplicates(subset='title')
df_merged = df_merged.merge(df_unique[['title', 'sentiment', 'polarity_score']], 
on='title', how='left')

print("Sentiment by Category:")
category_sentiment = df_merged.groupby(['category_name', 'sentiment']).size().unstack(fill_value=0)
print(category_sentiment)

# Most positive categories
print("\nMost Positive Categories (avg polarity score):")
avg_polarity = df_merged.groupby('category_name')['polarity_score'].mean().sort_values(ascending=False)
print(avg_polarity)

# Most positive titles
print("\nTop 5 Most Positive Titles:")
top_positive = df_unique[['clean_title', 'polarity_score']].sort_values('polarity_score', ascending=False).head(5)
print(top_positive.to_string())

# Most negative titles
print("\nTop 5 Most Negative Titles:")
top_negative = df_unique[['clean_title', 'polarity_score']].sort_values('polarity_score').head(5)
print(top_negative.to_string())

# ---Sentiment Visualizations ---
sns.set_theme(style="darkgrid")

# Chart 1: Overall Sentiment Pie Chart
plt.figure(figsize=(8, 8))
sentiment_counts = df_unique['sentiment'].value_counts()
colors = ['#2ecc71', '#95a5a6', '#e74c3c']
explode = (0.05, 0.05, 0.05)

plt.pie(sentiment_counts.values, 
        labels=sentiment_counts.index,
        autopct='%1.1f%%',
        colors=colors,
        explode=explode,
        shadow=True,
        startangle=140)

plt.title('Overall Sentiment of YouTube Trending\nVideo Titles in India', 
          fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('chart8_sentiment_pie.png', dpi=150)
plt.show()
print("Chart 8 saved!")

# Chart 2: Sentiment by Category (Stacked Bar)
plt.figure(figsize=(14, 7))

category_sentiment_pct = category_sentiment.div(category_sentiment.sum(axis=1), axis=0) * 100
category_sentiment_pct.plot(kind='barh', stacked=True, 
color=['#e74c3c', '#95a5a6', '#2ecc71'],
figsize=(14, 7))

plt.title('Sentiment Distribution by Category', fontsize=16, fontweight='bold')
plt.xlabel('Percentage (%)', fontsize=13)
plt.ylabel('Category', fontsize=13)
plt.legend(title='Sentiment', bbox_to_anchor=(1.05, 1))
plt.tight_layout()
plt.savefig('chart9_sentiment_by_category.png', dpi=150)
plt.show()
print("Chart 9 saved!")

# Chart 3: Polarity Score Distribution
plt.figure(figsize=(12, 6))

sns.histplot(data=df_unique, x='polarity_score', bins=50, 
             kde=True, color='steelblue')

plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Neutral Line')
plt.axvline(x=df_unique['polarity_score'].mean(), color='green', 
            linestyle='--', linewidth=2, label=f'Mean: {df_unique["polarity_score"].mean():.3f}')

plt.title('Distribution of Polarity Scores in YouTube Titles', 
          fontsize=16, fontweight='bold')
plt.xlabel('Polarity Score (-1=Negative, 0=Neutral, +1=Positive)', fontsize=13)
plt.ylabel('Number of Videos', fontsize=13)
plt.legend()
plt.tight_layout()
plt.savefig('chart10_polarity_distribution.png', dpi=150)
plt.show()
print("Chart 10 saved!")

# Chart 4: Average Views by Sentiment
plt.figure(figsize=(8, 6))

sentiment_views = df_merged.groupby('sentiment')['views'].mean().sort_values(ascending=False)
colors = ['#2ecc71' if s == 'Positive' else '#e74c3c' if s == 'Negative' else '#95a5a6' 
          for s in sentiment_views.index]

sns.barplot(x=sentiment_views.index, y=sentiment_views.values, palette=colors)

plt.title('Do Positive Titles Get More Views?', fontsize=16, fontweight='bold')
plt.xlabel('Sentiment', fontsize=13)
plt.ylabel('Average Views', fontsize=13)

for i, v in enumerate(sentiment_views.values):
    plt.text(i, v + 10000, f'{v:,.0f}', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('chart11_views_by_sentiment.png', dpi=150)
plt.show()
print("Chart 11 saved!")

print("\nTask 4 - Sentiment Analysis Completed!")
print("Total charts created: 11")