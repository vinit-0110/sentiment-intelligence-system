"""Reusable EDA visualization helpers."""
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud


def plot_distribution(data):
    fig, ax = plt.subplots(figsize=(7, 4)); sns.countplot(data=data, x="label", order=["Negative", "Neutral", "Positive"], palette="Set2", ax=ax)
    ax.set(title="Training sentiment distribution", xlabel="Sentiment", ylabel="Review count"); fig.tight_layout(); return fig


def plot_wordcloud(data, label):
    text = " ".join(data.loc[data.label == label, "clean_text"].astype(str))
    cloud = WordCloud(width=900, height=420, background_color="white", collocations=False, random_state=42).generate(text or "no text")
    fig, ax = plt.subplots(figsize=(10, 4)); ax.imshow(cloud, interpolation="bilinear"); ax.axis("off"); ax.set_title(f"{label} review terms"); fig.tight_layout(); return fig
