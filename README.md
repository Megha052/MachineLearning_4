# Text Classification, Dimensionality Reduction & Clustering

## 📌 Project Overview

This project explores text classification and unsupervised learning using a collection of documents from multiple newsgroup categories.

The project follows an end-to-end Natural Language Processing (NLP) and Machine Learning pipeline:

Text Documents  
↓  
TF-IDF Vectorization  
↓  
Sparse Document-Term Matrix  
↓  
Dimensionality Reduction  
↓  
SVD / UMAP  
↓  
K-Means Clustering  
↓  
KNN Classification  
↓  
Model Evaluation

The main goal was to understand how different text representations, dimensionality-reduction techniques, and machine learning algorithms affect clustering and classification performance.

---

## 🎯 Objectives

- Convert text documents into numerical representations using TF-IDF
- Analyze the sparsity of text-based feature matrices
- Reduce high-dimensional text representations using SVD and UMAP
- Visualize and analyze document clusters
- Determine an appropriate number of K-Means clusters using silhouette scores
- Investigate how discovered clusters correspond to original document categories
- Apply K-Nearest Neighbors (KNN) classification
- Compare SVD and UMAP representations for classification
- Evaluate models using accuracy, precision, recall, and F1-score

---

## 📊 Dataset

The project uses text documents from seven newsgroup categories:

| Category | Label |
|---|---:|
| `comp.graphics` | 1 |
| `rec.autos` | 7 |
| `rec.sport.hockey` | 10 |
| `sci.med` | 13 |
| `soc.religion.christian` | 15 |
| `talk.politics.guns` | 16 |
| `talk.politics.mideast` | 17 |

The original input to the pipeline is unstructured text.

---

## 🔤 TF-IDF Feature Engineering

TF-IDF stands for **Term Frequency-Inverse Document Frequency**.

It converts text into numerical features by considering both:

- How frequently a term occurs within a document
- How common or rare the term is across the entire collection of documents

Words that occur frequently within a document but are relatively uncommon across the dataset receive higher weights, while common words receive lower weights.

The resulting representation is a **document-term matrix**, where:

- Rows represent documents
- Columns represent terms/features
- Values represent TF-IDF weights

---

## 🧮 Sparse Matrix Analysis

Text datasets naturally produce high-dimensional sparse matrices because each document contains only a small portion of the complete vocabulary.

The project analyzed the sparsity of the TF-IDF representation.

The average number of non-zero elements per row was approximately:

**170.56**

This demonstrates why sparse matrix representations are useful for text-based machine learning problems.

---

## 📉 Dimensionality Reduction

The TF-IDF representation can contain a very large number of dimensions, making it difficult to visualize and potentially expensive to process.

Two dimensionality-reduction techniques were explored:

### SVD

**Singular Value Decomposition (SVD)** was used to create a lower-dimensional representation of the original TF-IDF matrix.

The first three examined dimensions explained relatively small portions of the total variance:

- Dimension 1: `0.01618638`
- Dimension 2: `0.00617073`
- Dimension 3: `0.00540306`

This demonstrated that a small number of SVD dimensions did not capture all of the information contained in the original high-dimensional representation.

### UMAP

**UMAP (Uniform Manifold Approximation and Projection)** was also used to generate a lower-dimensional representation.

The UMAP visualization showed more clearly separated groups of documents compared with the SVD representation in this experiment.

---

## 🔍 K-Means Clustering

K-Means was used as an unsupervised learning algorithm to identify groups of similar documents.

Different values of `K` were evaluated, ranging from:

`K = 5` to `K = 20`

The **silhouette score** was used to evaluate clustering quality.

The best result was obtained with:

**K = 11**

with a silhouette score of approximately:

**0.46**

---

## 📐 Silhouette Score

The silhouette score measures how well a data point fits within its assigned cluster compared with the nearest alternative cluster.

The score ranges approximately from:

`-1` to `1`

Higher values generally indicate better-defined clusters.

Using silhouette analysis allowed the project to select the K-Means configuration based on the structure of the data rather than choosing the number of clusters arbitrarily.

---

## 🔬 Cluster Analysis

The resulting **11 clusters** did not correspond one-to-one with the seven original categories.

Multiple clusters sometimes represented different subgroups within the same original category.

For example, multiple clusters were associated with the `sci.med` category.

This demonstrates that documents belonging to the same broad topic can contain different vocabulary and semantic subtopics, causing an unsupervised algorithm to separate them into multiple clusters.

The project examined documents closest to cluster centers to investigate the characteristics of overlapping clusters.

---

## 🤖 K-Means Classification Experiment

The discovered K-Means clusters were mapped back to the original document categories to evaluate how well the unsupervised clusters aligned with the known labels.

The resulting test accuracy was:

**21.19%**

### Micro-Averaged Metrics

- Precision: **21.19%**
- Recall: **21.19%**
- F1-score: **21.19%**

### Macro-Averaged Metrics

- Precision: **16.44%**
- Recall: **20.70%**
- F1-score: **17.52%**

The results demonstrated that the unsupervised clusters did not align particularly well with the original class labels.

---

## 🧠 K-Nearest Neighbors (KNN)

KNN was then used as a supervised classification approach.

Two reduced-dimensional representations were evaluated:

1. KNN using SVD embeddings
2. KNN using UMAP embeddings

The KNN configuration used:

`n_neighbors = 100`

The objective was to determine whether the reduced-dimensional representations preserved useful neighborhood relationships between documents belonging to similar categories.

---

## 📈 Results

The UMAP representation produced substantially better classification performance with KNN.

### KNN + UMAP

**Accuracy: 77.12%**

### Micro-Averaged Metrics

- Precision: **77.12%**
- Recall: **77.12%**
- F1-score: **77.12%**

### Macro-Averaged Metrics

- Precision: **77.90%**
- Recall: **77.13%**
- F1-score: **77.11%**

---

## 📊 Model Comparison

| Approach | Accuracy |
|---|---:|
| K-Means cluster-to-class mapping | **21.19%** |
| KNN + UMAP | **77.12%** |

The results demonstrate a substantial difference between using unsupervised clusters for classification and using a supervised KNN model with a useful reduced-dimensional representation.

---

## 💡 Key Findings

- TF-IDF provides an effective numerical representation of text for traditional machine learning.
- Text representations are naturally high-dimensional and sparse.
- SVD can reduce dimensionality, but a small number of components may retain only a limited amount of the original variance.
- UMAP produced clearer visual separation between document groups than SVD in this experiment.
- K-Means identified meaningful groups, but the resulting clusters did not directly correspond to the original categories.
- The optimal K-Means configuration based on silhouette analysis was **K = 11**.
- K-Means achieved **21.19% accuracy** when clusters were mapped to the original classes.
- KNN performed substantially better using UMAP embeddings, achieving **77.12% accuracy**.
- The experiment demonstrated the importance of selecting an appropriate data representation for downstream machine learning tasks.

---

## 🛠️ Technologies & Algorithms

### Programming

- Python

### NLP / Feature Engineering

- TF-IDF
- Sparse Matrix Representation

### Dimensionality Reduction

- SVD
- UMAP

### Machine Learning

- K-Means Clustering
- K-Nearest Neighbors (KNN)

### Evaluation

- Accuracy
- Precision
- Recall
- F1-score
- Silhouette Score
- Micro Averaging
- Macro Averaging

### Libraries

- Scikit-learn
- UMAP
- NumPy
- Matplotlib
