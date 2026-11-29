# Corn Leaf Disease Classification 🌽

## Why I Built This
Crop diseases wipe out massive portions of corn harvests every year, and catching them early is the hardest part for farmers. While working on this problem, I noticed that many existing plant disease datasets were either imbalanced or lacked clean, real-world field photos. 

To bridge that gap, I put together a balanced, **4,000-image dataset** on [Kaggle](https://www.kaggle.com/datasets/ndisan/corn-leaf-disease) and built a deep learning pipeline to accurately tell healthy leaves apart from three common diseases: **Leaf Blight**, **Leaf Spot**, and **Leaf Rust**.

## How the Data Was Collected
Rather than relying purely on scraped internet photos, a huge part of this dataset comes straight from the field:
* **On-the-ground capture:** Photos were taken across a 10-hectare corn farm in Polagan Village, Sampang District using a 16 MP mobile camera. To keep the model focused on the leaf texture and spots rather than messy soil or sky backgrounds, a plain white sheet of paper was held behind each leaf during capture.
* **Balancing the classes:** These field photos were combined with existing samples from the *Corn-or-maize-leaf-disease* dataset so every single category has an equal **1,000 RGB images** (4,000 total).
