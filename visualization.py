# TASK 3: Data Visualization
# Dataset: YouTube Trending Videos - India

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Load the cleaned dataset that is already saved
df = pd.read_csv('cleaned_INvideos.csv')

# Set style for all charts
sns.set_theme(style="darkgrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12

print("Dataset loaded successfully!")
print(f"Total rows: {len(df)}")
print("Starting visualizations...\n")

# --- CHART 1: Top 10 Trending Categories (Bar Chart) ---
plt.figure(figsize=(12, 6))

category_counts = df['category_name'].value_counts().head(10)

sns.barplot(x=category_counts.values, y=category_counts.index, palette='viridis')

plt.title('Top 10 Most Trending Categories on YouTube India', fontsize=16, fontweight='bold')
plt.xlabel('Number of Trending Videos', fontsize=13)
plt.ylabel('Category', fontsize=13)

# Add value labels on each bar
for i, v in enumerate(category_counts.values):
    plt.text(v + 50, i, str(v), va='center', fontweight='bold')

plt.tight_layout()
plt.savefig('chart1_trending_categories.png', dpi=150)
plt.show()
print("Chart 1 saved!")

# --- CHART 2: Videos Published by Day of Week ---
plt.figure(figsize=(12, 6))

day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
day_counts = df['publish_day'].value_counts().reindex(day_order)

sns.barplot(x=day_order, y=day_counts.values, palette='coolwarm')

plt.title('Which Day Do Most YouTube Creators Publish?', fontsize=16, fontweight='bold')
plt.xlabel('Day of Week', fontsize=13)
plt.ylabel('Number of Videos', fontsize=13)

for i, v in enumerate(day_counts.values):
    plt.text(i, v + 30, str(v), ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('chart2_publish_day.png', dpi=150)
plt.show()
print("Chart 2 saved!")

# --- CHART 3: Average Views by Category ---
plt.figure(figsize=(12, 6))

category_views = df.groupby('category_name')['views'].mean().sort_values(ascending=False)

sns.barplot(x=category_views.values, y=category_views.index, palette='magma')

plt.title('Average Views per Category on YouTube India', fontsize=16, fontweight='bold')
plt.xlabel('Average Views', fontsize=13)
plt.ylabel('Category', fontsize=13)
plt.tight_layout()
plt.savefig('chart3_avg_views_category.png', dpi=150)
plt.show()
print("Chart 3 saved!")

# --- CHART 4: Views vs Likes Scatter Plot ---
plt.figure(figsize=(12, 6))

# Use only top 5 categories for cleaner look
top_categories = df['category_name'].value_counts().head(5).index
df_top = df[df['category_name'].isin(top_categories)]

sns.scatterplot(data=df_top, x='views', y='likes', 
                hue='category_name', alpha=0.5, palette='tab10')

plt.title('Views vs Likes by Category', fontsize=16, fontweight='bold')
plt.xlabel('Views', fontsize=13)
plt.ylabel('Likes', fontsize=13)
plt.legend(title='Category', bbox_to_anchor=(1.05, 1))
plt.tight_layout()
plt.savefig('chart4_views_vs_likes.png', dpi=150)
plt.show()
print("Chart 4 saved!")

# --- CHART 5: Correlation Heatmap ---
plt.figure(figsize=(8, 6))

corr = df[['views', 'likes', 'dislikes', 'comment_count', 'engagement_rate']].corr()

sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', 
            linewidths=0.5, square=True)

plt.title('Correlation Heatmap of YouTube Metrics', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('chart5_correlation_heatmap.png', dpi=150)
plt.show()
print("Chart 5 saved!")

# --- CHART 6: Publishing Hour Heatmap (Hour vs Day) ---
plt.figure(figsize=(14, 6))

# Create a pivot table of hour vs day
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
pivot = df.pivot_table(values='views', index='publish_day', 
                       columns='publish_hour', aggfunc='mean')
pivot = pivot.reindex(day_order)

sns.heatmap(pivot, cmap='YlOrRd', linewidths=0.3)

plt.title('Average Views by Publishing Hour & Day', fontsize=16, fontweight='bold')
plt.xlabel('Hour of Day (0-23)', fontsize=13)
plt.ylabel('Day of Week', fontsize=13)
plt.tight_layout()
plt.savefig('chart6_hour_day_heatmap.png', dpi=150)
plt.show()
print("Chart 6 saved!")

# --- CHART 7: Top 10 Channels by Trending Count ---
plt.figure(figsize=(12, 6))

top_channels = df['channel_title'].value_counts().head(10)

sns.barplot(x=top_channels.values, y=top_channels.index, palette='Set2')

plt.title('Top 10 Most Trending YouTube Channels in India', fontsize=16, fontweight='bold')
plt.xlabel('Number of Trending Videos', fontsize=13)
plt.ylabel('Channel', fontsize=13)

for i, v in enumerate(top_channels.values):
    plt.text(v + 1, i, str(v), va='center', fontweight='bold')

plt.tight_layout()
plt.savefig('chart7_top_channels.png', dpi=150)
plt.show()
print("Chart 7 saved!")

print("\n All Charts Completed! Task 3 Done!")