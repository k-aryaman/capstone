Large-Scale Data Mining: Models and Algorithms ECE 219 Winter 26 Prof. Vwani Roychowdhury 

UCLA, Department of ECE 

Project 1: Embedding for Text Mining and Natural Language Processing: Comparing Traditional methods with Generative AI methods 

Due Jan 23, 2026, by 11:59 PM 

Overview 

Text cannot be used directly by most machine learning models: raw documents are variable length strings, while standard classifiers expect fixed-length numerical vectors. A central step in any text pipeline is therefore to convert each document into a *representation* (also called an *embedding*) that maps the raw text into a vector space where similarity and category structure can be learned. 

In this project, the main focus is to build and compare document representations for a news-article categorization task. Classification is used as a *downstream probe* to measure how informative different embeddings are. We will construct document embeddings using multiple approaches (e.g., TF–IDF, pretrained GloVe-based embeddings, and an LLM encoder), reduce their dimensionality, and then train simple classifiers on top. 

Finally, we will shift to a second dataset designed to stress *semantic understanding* rather than surface-level lexical overlap, to illustrate why modern pretrained LLM embeddings can be substantially stronger, and where TF–IDF and GloVe-style representations may break down. 

The project consists of the following ML components: 

1\. Embedding / Feature Extraction: Construct document representations from raw text using TF–IDF and pretrained embeddings (e.g., GloVe and/or an LLM encoder). 

2\. Dimensionality Reduction: Apply methods such as PCA/LSI (SVD-based) and non negative matrix factorization (NMF) to obtain compact, informative embeddings suitable for classical ML models. 

3\. Simple Downstream Classifiers: Train common lightweight models (e.g., Logistic Re gression and Linear SVM) on top of the embeddings to probe how well the representations separate categories. 

4\. Evaluation of the Pipeline: Evaluate and diagnose results using cross-validation and hyperparameter search (e.g., GridSearch), and report standard metrics (e.g., accuracy/F1 and confusion matrices). 

1  
Dataset Examination 

Please access the dataset at this link. We are using a custom dataset that was designed specifically for this quarter 1. Note: Do not attempt to open the downloaded file in Excel \- the formatting of file when visualized in Excel might suggest the data is corrupted, but this is not true. Consider exploring the dataset using Pandas. You might find the following Pandas functions helpful (in no specific order): read csv, head, hist, shape. 

QUESTION 1: Provide answers to the following questions: 

• *Overview:* How many rows (samples) and columns (features) are present in the dataset? 

• *Histograms:* Plot 3 histograms on : (a) The total number of alpha-numeric characters per data point (row) in the feature full text: i.e count on the x-axis and frequency on the y-axis; (b) The column leaf label – class on the x-axis; (c) The column root label – class on the x-axis. 

• *Interpret Plots:* Provide qualitative interpretations of the histograms. 

The two sets of labels leaf label and root label are hierarchically arranged as follows: 

| root label  | sports  |  |  |  |  | climate |  |  |  |  |
| :---: | :---: | :---: | :---: | :---: | :---: | ----- | :---: | :---: | :---: | :---: |
| leaf label  | basketball  | baseball  | tennis  | football  | soccer | forest fire  | flood  | earthquake  | drought  | heatwave |

Preparing Training Sets 

For the first part of the project, we will be using only the full text column as the *raw* features per sample (row) and the root label column as the label for each sample. The root labels are well-separated. Before continuing on, *please set the random seed as follows to ensure consistency:* 

import numpy as np   
import random 

np.random.seed(42)   
random.seed(42) 

1 Splitting the entire dataset into training and testing data 

In order to measure performance, we split the dataset into a training and a testing set. We train on the training set and evaluate on the testing set. Note: Do not train on the testing set. We will reuse the same split for both root label (binary) and leaf label (multiclass) experiments. We create the sets with a Pandas dataframe input that contains the entire dataset df. Please make sure that the random seeds are set and the fraction of the test set is 0*.*2: 

from sklearn.model\_selection import train\_test\_split   
train, test \= train\_test\_split(df\[\["full\_text","root\_label"\]\], test\_size\=0.2) 

1This dataset was extracted from the search feature in The GDELT Project and a recursive crawler that traverses resulting news links 

2  
from sklearn.model\_selection import train\_test\_split 

train, test \= train\_test\_split(   
df\[\["full\_text", "root\_label", "leaf\_label"\]\],   
test\_size\=0.2   
) 

train and test contain the dataframes containing specific rows pertaining to the training data and testing data respectively. 

QUESTION 2: Report the number of training and testing samples. 

1 Embedding / Feature Extraction 

1 TF-IDF 

Since the full text column contains the *raw* features to describe each data point, we seek *a feature extraction module that encodes raw text features into processed computationally compat ible features.* 

A good representation should retain enough class-discriminating information post-processing to competitively perform classification, yet in the meantime, be concise to avoid computational intractability and over fitting. 

A first model: The Bag-of-Words (BOW): One feature extraction technique is the “Bag of Words” model, where a document – in this case the full text feature of one data point – is represented as a histogram of word frequencies, or other statistics, within a fixed vocabulary of words. The vocabulary is aggregated from the training set (process described below). 

Compiling the Vocabulary: (a) Each raw feature (text segment) is split into sentences; (b) Each sentence is split into words; (c) The list of words PER sentence are passed jointly into a position tagger to identify the nouns, verbs, adjectives etc.; (d) These tags are used to *lemmatize*/stem 2each word; (e) Words are filtered: Very rare or very frequent words (the number of documents they occur in, or the number of times they occur within a document) are removed, digits and punctuation-dominant words are removed, and stopwords, words contained in a database of common words are removed; (f) Remaining words are added to the vocabulary. Say that the selected set of words that compose the vocabulary form a set *W*. For a dataset *D*, the processed features can be collectively represented as a data matrix *X ∈* R*|D×|W|*. So each row captures the count of each word (the histogram) per data point. 

An Example: If a test data point’s raw feature contains the text, 

*“On Saturday, the NHL hockey team went to the school to volunteer and educate. Outreach is required for hockey, which is dying in popularity in recent years.”* 

2*Lemmatization:* Lemmatization uses a prelearned vocabulary and morphological information of words in-sentence context, normally aiming to remove inflectional endings only and to return the base or dictionary form of a word, which is known as the lemma. 

*Stemming:* Stemming is a crude heuristic that removes the rightmost characters of words in the hope of mapping multiple word derivatives to the same root word. 

*If confronted with the word “saw”, stemming might return just “s”, whereas lemmatization would attempt to return either “see” or “saw” depending on whether the use of the word was as a verb or a noun.* 

3  
and *W* \= \[“*hockey′′,* “*volunteer′′,* “*sport′′*\], the row in *X* corresponding to this data point would be \[2*,* 1*,* 0\] because “hockey” appears twice, “volunteer” appears once, and “sport” does not appear at all (though it might appear in another data point. *Remember* the vocabulary is aggregated *across* the training set.) 

During Testing: Each text sample in the testing set is similarly processed to those during training; however words are no longer added to *W* – this was fixed during training. Instead *if a word that exists in the vocabulary occurs in the processed words from a testing sample, its count is incremented in the resulting feature matrix X.* 

To avoid adding to the vocabulary during testing *and* to avoid training on the test set in general please note *as a rule*: For most of this project you will be using the NLTK and sci-kit learn (sklearn) libraries for text processing and classifier design. In sklearn, in particular, *only* use the functions fit transform and fit on the training set and *only* use transform on the testing set. 

The better model: The Term Frequency-Inverse Document Frequency Model (TF IDF): *“document” and “data point” are used interchangeably* While Bag-of-Words model con tinues to be used in many feature extraction pipelines, a *normalized* count vector that not only counts the number of times a word occurs in a document (*the term frequency*) but also scales the resulting count by the number of documents the word appears in (*the document frequency*) might provide a more valuable feature extraction approach. 

The focus on the document frequency (and more correctly the inverse of it) encourages the feature vector to *discriminate* between documents *as well as* represent a document. TF-IDF does not only ask “What is the frequency of different words in a document?” but rather “What is the frequency of words in a document specific to that document and which differentiates it from other documents? A human reading a particular news article in the sports section will usually ignore the contextually dominant words such as “sport”, “competition”, and “player” despite these words being frequent in every news article in the sports section. 

Such a context-based conditioning of information is widely observed. The human perception system usually applies a saturating function (such as a logarithm or square-root) to the actual input values into the vision model before passing it on to the neuronal network in the brain. This makes sure that a contextually dominant signal does not overwhelm the decision-making processes in the brain. The TF-IDF functions draw their inspiration from such neuronal sys tems. Here we define the TF-IDF score to be: 

TF-IDF(*d, t*) \= TF(*t, d*) *×* IDF(*t*) 

where TF(*d, t*) represents the frequency of word (processed, lemmatized, otherwise filtered) *t* in document *d*, and inverse document frequency is defined as: 

IDF(*t*) \= log   
 *n* 

DF(*t*) 


\+ 1 

where *n* is the total number of documents, and df(*t*) is the document frequency, *i.e.* the number of documents that contain the word *t*. 

import re   
def clean(text):   
text \= re.sub(r'^https?:\\/\\/.\*\[\\r\\n\]\*', '', text, flags\=re.MULTILINE) texter \= re.sub(r"\<br /\>", " ", text) 

texter \= re.sub(r"\&quot;", "\\"",texter)   
texter \= re.sub('&\#39;', "\\"", texter) 

4  
texter \= re.sub('\\n', " ", texter)   
texter \= re.sub(' u '," you ", texter)   
texter \= re.sub('\`',"", texter)   
texter \= re.sub(' \+', ' ', texter)   
texter \= re.sub(r"(\!)\\1+", r"\!", texter)   
texter \= re.sub(r"(\\?)\\1+", r"?", texter)   
texter \= re.sub('\&amp;', 'and', texter)   
texter \= re.sub('\\r', ' ',texter)   
clean \= re.compile('\<.\*?\>')   
texter \= texter.encode('ascii', 'ignore').decode('ascii')   
texter \= re.sub(clean, '', texter)   
if texter \== "":   
texter \= ""   
return texter 

QUESTION 3: Use the following specs to extract features from the textual data: 

• Before doing anything, please clean each data sample using the code block provided above. This function helps remove many but not all HTML artefacts from the crawler’s output. You can also build your own cleaning module if you find this function to be ineffective. 

• Use the “english” stopwords of the CountVectorizer 

• Exclude terms that are numbers (e.g. “123”, “-45”, “6.7” etc.) 

• Perform lemmatization with nltk.wordnet.WordNetLemmatizer and pos tag • Use min df=3 

Please answer the following questions: 

• What are the pros and cons of lemmatization versus stemming? How do these processes affect the dictionary size? 

• min df means *minimum document frequency*. How does varying min df change the TF-IDF matrix? 

• Should I remove stopwords before or after lemmatizing? Should I remove punctuations before or after lemmatizing? Should I remove numbers before or after lemmatizing? Hint: Recall that the full sentence is input into the Lemmatizer and the lemmatizer is tagging the position of every word based on the sentence structure. 

• Report the shape of the TF-IDF-processed train and test matrices. The number of rows should match the results of Question 2\. The number of columns should roughly be in the order of *k×*103. This dimension will vary depending on your exact method of cleaning and lemmatizing and that is okay. 

The following functions in sklearn will be useful: CountVectorizer, TfidfTransformer, About Lemmatization and for the daring, Pipeline. 

2 GLoVE: Better Word Embedding 

In the previous parts of this project we relied on the TF-IDF vector representation of text for our feature extraction. There are two disadvantage of such a representation: 

5  
1\. TF-IDF vectors are not learned from a larger universal set of documents: The fixed vocabulary is generated from the training corpus: The representation generation process is not well-transferable to other tasks or datasets. *As humans, we do not learn to identify critical features of a document from a limited set of documents; rather we have a more general corpus from which we model our feature extractors and apply them on a specific document.* 

2\. TF-IDF does not attempt to condition the representation of a word with respect to its context (words around it) within a document. It calculates the scores based on relative occurrences of words in the text. 

In this section we extract word features using a framework called GLoVE: Global Vectors for Word Representation. These features are trained on a much larger text corpus to take into account the broader contexts of words while forming *word representations*, making the final vectors informative and useful in a downstream task without any supervision or knowledge of the data used in the task. 

*A word representation is most often a vector of fixed dimension that captures the meaning of a target word by relating its numerical vector to other vectors in an estimated vector space.* GLoVE in particular, measures the *similarity* between a pair of words by their representations’ Euclidean distance in the vector space of representations. 

QUESTION 4: Read the paper about GLoVE embeddings \- found here and answer the following subquestions: 

(a) Why are GLoVE embeddings trained on the ratio of co-occurrence probabilities rather than the probabilities themselves? 

(b) In the two sentences: “James is running in the park.” and “James is running for the presidency.”, would GLoVE embeddings return the same vector for the word running in both cases? Why or why not? 

(c) What do you expect for the values of, 

*||*GLoVE\["left"\] \- GLoVE\["right"\]*||*2, *||*GLoVE\["wife"\] \- GLoVE\["husband"\]*||*2 and *||*GLoVE\["wife"\] \- GLoVE\["orange"\]*||*2 ? Compare these values. 

(d) Given a word, would you rather stem or lemmatize the word before mapping it to its GLoVE embedding? 

Please download the glove.6B.zip embedding file from the link below: https://nlp.stanford. edu/projects/glove/. Note that the zip file contains 4 different versions of GLoVE. Use glove.6B.300d.txt for this project. The code below shows how to use GLOVE embedding: 

embeddings\_dict \= {}   
dimension\_of\_glove \= 300   
with open("glove/glove.6B.300d.txt", 'r') as f: *\# if 'r' fails with unicode ,→ error, please use 'rb'* 

for line in f:   
values \= line.split()   
word \= values\[0\]   
vector \= np.asarray(values\[1:\], "float32")   
embeddings\_dict\[word\] \= vector 

6  
GLoVE embedding is a representation for each word while TF-IDF vector is per text seg ment. A text segment consists of many words. 

Simple concatenation of all of the embeddings of words in that segment will result in a high dimensional vector representation of varying sizes. Therefore, we need to design a feature construction procedure to make use of the word embeddings. The goals include: 

1\. The representation of segments of text of varying lengths – we plotted the histogram in Question 1 – should be mapped into the same dimension to facilitate downstream applications; 

2\. The representation should be a sufficient description of the content of a document, so as to support the classification. 

QUESTION 5: GLoVE *→* document embeddings. Our goal in this part is to convert each news article into a single fixed-dimensional vector embedding using pretrained GLoVE word vectors. Focus on embedding the full text field (you may optionally incorporate other columns such as keywords, but full text should be the primary input). 

(a) Describe a feature construction pipeline that maps each document to a vector using GLoVE. You must follow these rules: 

• The final document embedding must have dimension *at most* the GLoVE word embedding dimension (e.g., *≤* 300 if using glove.6B.300d). 

• You may not use TF–IDF scores or any corpus-level weighting scheme that requires access to the full dataset (beyond the provided train/test split). 

• Your document embedding must be computed by aggregating word embeddings from the document (e.g., normalize word vectors, then average/sum; you may also consider simple heuristics such as ignoring stopwords or handling out-of-vocabulary tokens). 

(b) Implement your pipeline and report: (i) the shapes of the resulting train/test embedding matrices, and (ii) the out-of-vocabulary (OOV) rate of tokens under your chosen GLoVE vocabulary. 

3 Transformer Encoders as Document Embedding Models (“LLM embeddings”) 

TF–IDF and GLoVE produce useful representations, but they have limitations: TF–IDF is corpus-specific and sparse, and GLoVE assigns a single (non-contextual) vector per word type. Modern Transformer-based encoders (e.g., BERT-like models and sentence embedding models) instead use *self-attention* to produce *contextual* representations: each token embedding depends on surrounding words, and the model can capture word order and long-range dependencies. 

To use a Transformer encoder for document-level classification, we typically compute a single fixed-length vector for each document by *pooling* token-level embeddings (e.g., mean pooling over tokens, or using a special \[CLS\] token representation). Importantly, in this project we treat the Transformer as a *pretrained embedding model* (not an instruction-following chat model): we use it to generate embeddings, and then train a simple classifier on top in later sections. 

QUESTION 6: LLM Encoder Embeddings for News Articles (Document-level) 

Choose a pretrained Transformer embedding model (e.g., sentence-transformers/all-MiniLM-L6-v2 or intfloat/e5-base-v2) and compute a vector embedding for each article using the full text field. 

7  
(a) Handling long documents. Transformer encoders have a maximum input length (often 512 tokens). Choose one strategy and justify it: 

• truncate the document to the maximum length, *or* 

• chunk the document into multiple windows and aggregate the chunk embeddings (e.g., average). 

Report either (i) the fraction of documents that were truncated, or (ii) the average number of chunks per document. 

(b) Deliverables. Report the shape of the resulting train and test embedding matrices, and the embedding dimension produced by your model. 

You may find how to use such LLM encoders in the helper code. 

2 Dimensionality Reduction 

After applying the above operations, the dimensionality of the representation vectors can be large. This is especially true for TF–IDF, where each document is represented in a very high dimensional (and typically sparse) vocabulary space. Many classical learning algorithms may perform poorly or become inefficient in this regime. Since the TF–IDF matrix is often sparse and approximately low-rank, a common remedy is to *project points from the original feature space into a lower-dimensional space* that preserves most of the useful structure. 

In contrast, pretrained dense embeddings such as GLoVE-based document vectors or Trans former/LLM encoder embeddings already live in moderate dimensions (e.g., 300–768) and are not sparse; dimensionality reduction is therefore optional for them (mainly for efficiency or for an apples-to-apples comparison with TF–IDF). In this project, we focus on two dimensionality reduction methods for TF–IDF: Latent Semantic Indexing (LSI) and Non-negative Matrix Fac torization (NMF). Both aim to minimize the Mean Squared reconstruction error (MSE) between the original TF–IDF data matrix and a reconstruction from its low-dimensional approximation. Recall that our data is the term-document TF–IDF matrix, whose rows correspond to TF–IDF representations of documents, *i.e.*   
 

 

. 

X \=   
   
tfidf(*d*1*, t*1) *· · ·* tfidf(*d*1*, tm*)    
tfidf(*d*2*, t*1) *· · ·* tfidf(*d*2*, tm*) .........   
tfidf(*dn, t*1) *· · ·* tfidf(*dn, tm*) 

Latent Semantic Indexing (LSI): The LSI representation is obtained by computing left and right singular vectors corresponding to the top *k* largest singular values of the term-document TF-IDF matrix X. 

We perform Singular Value Decomposition (SVD) on the matrix X, resulting in X \= UΣVT where U and V orthogonal. Let the singular values in Σ be sorted in descending order, then the first *k* columns of U and V are called U*k* and V*k* respectively. V*k* consists of the principle components of matrix X in the feature space. 

Then we use (XV*k*) (which is also equal to (U*k*Σ*k*)) as the dimension-reduced data matrix, where rows still correspond to documents, only now each data point can be represented in a 

8  
(far) lower dimensional space. In this way, the number of features is reduced. LSI is similar to Principal Component Analysis (PCA), and you can see the lecture notes for their relationships. 

Having obtained U and V, to reduce the *test* data, we ONLY multiply the test TF-IDF matrix X*t* by V*k*, *i.e.* X*t,*reduced \= X*t*V*k*. By doing so, we actually project the test TF-IDF vectors onto the previously learned principle components from training, and use the projections as the dimensionality-reduced data. 

Non-negative Matrix Factorization (NMF): NMF tries to approximate the data matrix X *∈* R*n×m* (*n* \= *|D|* docs and *m* \= *|W|* terms) with WH (W *∈* R*n×r*, H *∈* R*r×m*). Concretely, 

it finds the non-negative matrices W and H s.t. *∥*X *−* WH*∥*2*F*is minimized (*∥*A*∥F ≡* ).   
s~~X~~ *i,j*   
*A*2*ij* 

Then we use W as the dim-reduced data matrix, and in the fit step, we calculate both W and H. The intuition behind this is that we are trying to describe the documents (the rows in X) as a (non-negative) linear combination of *r* topics: 

X \= 

    
xT1... xT*n*   
 

 *≈* WH \= 

   
*w*11 *w*12 *· · · w*1*r* ............   
 

*wn*1 *wn*2 *· · · wmr* 

    
 

hT1... hT*r* 


Here we see hT1*, . . . ,* hT*r*as *r* “topics”, each of which consists of *m* scores, indicating how impor tant each term is in the topic. Then xT*i ≈ wi*1hT1 \+ *wi*2hT2 \+ *· · ·* \+ *wir*hT*r*, *i* \= 1*, . . . , n*. 

Now how do we calculate the dim-reduced test data matrix? Again, we try to describe the document vectors (rows by our convention here) in the test data (call it X*t*) with (non-negative) linear combinations of the “topics” we learned in the fit step. The “topics”, again, are the rows of H matrix, *{*hT*i }ri*\=1. How do we do that? Just solve the optimization problem 

W*t≥*0*∥*X*t −* W*t*H*∥*2*F*   
min 

where H is fixed as the H matrix we learned in the fit step. Then W*t*is used as the dim-reduced version of X*t*. 

QUESTION 7: Dimensionality reduction (required for TF–IDF; optional for GLoVE/LLM embeddings). 

• TF–IDF \+ LSI (required). Fit an LSI model (TruncatedSVD) on the *training* TF–IDF matrix for *k ∈* \[1*,* 5*,* 10*,* 25*,* 50*,* 100*,* 500*,* 1000\]. Plot the *cumulative explained variance ratio* versus *k*. For the next sections, use *k* \= 25 and report the shapes of the reduced train/test matrices. 

• TF–IDF \+ NMF (required). Fit an NMF model with *k* \= 25 components on the *training* TF–IDF matrix and transform both train/test. Compute the reconstruction *MSE* for both LSI and NMF using the same *k* \= 25: 

MSE \= 1*nm∥*X *−* Xb *∥*2*F.*   
Which method gives smaller reconstruction error, and why? 

• (Optional) GLoVE / LLM embeddings. If you computed dense document embeddings (GLoVE or an LLM encoder), optionally apply PCA (or TruncatedSVD) to reduce them to *k* \= 25 dimensions. Report the reduced train/test shapes and the (cumulative) explained variance at *k* \= 25\. 

9  
3 Classification Algorithms 

In this part, you will train and evaluate classifiers on top of the document embed dings you built earlier. By default, use the TF–IDF representation reduced with LSI (use your choice of *k*). If you also computed GLoVE-based document embeddings and/or Trans former (LLM encoder) document embeddings, you will additionally evaluate those embeddings with the same classifiers to compare representation quality. (Dimensionality reduction is re quired for TF–IDF and optional for pretrained dense embeddings.) You will then evaluate the trained classifiers with test data. Your task would be to classify the documents into two classes (for now a binary classification task) sports versus climate. 

Classification Measures: Classification quality can be evaluated using different measures such as precision, recall, F-score, etc. Refer to the discussion material to find their definition. 

Depending on application, the true positive rate (TPR) and the false positive rate (FPR) have different levels of significance. In order to characterize the trade-off between the two quantities, we plot the receiver operating characteristic (ROC) curve. For binary classification, the curve is created by plotting the true positive rate against the false positive rate at various threshold settings on the probabilities assigned to each class (let us assume probability *p* for class 0 and 1 *− p* for class 1). In particular, a threshold *t* is applied to value of *p* to select between the two classes. The value of threshold *t* is swept from 0 to 1, and a pair of TPR and FPR is got for each value of *t*. The ROC is the curve of TPR plotted against FPR. 

Support Vector Machines (SVM): Linear Support Vector Machines are seemingly effi cient when dealing with sparse high dimensional datasets, including textual data. They have been shown to have good generalization and test accuracy, while having low computational complexity. 

These models learn a vector of feature weights, w, and an intercept, *b*, given the *training* dataset. Once the weights are learned, the label of a data point is determined by thresholding wTx \+ *b* with 0, *i.e.* s*ign*(wTx \+ *b*). Alternatively, one produce probabilities that the data point belongs to either class, by applying a logistic function instead of hard thresholding, *i.e.* calculating *σ*(wTx \+ *b*). 

The learning process of the parameter w and *b* involves solving the following optimization   
problem: 

min   
w*,b* 

2*∥*w*∥*22 \+ *γ*X*n*   
1 

*i*\=1   
*ξi* 

*s.t. yi*(wTx*i* \+ *b*) *≥* 1 *− ξi*   
*ξi ≥* 0*,*   
*∀i ∈ {*1*, . . . , n}* 

where x*i*is the *i*th data point, and *yi ∈ {*0*,* 1*}* is its class label. 

Minimizing the sum of the slack variables corresponds to minimizing the loss function on the training data. On the other hand, minimizing the first term, which is basically a regularization term, corresponds to maximizing the margin between the two classes. Note that in the objective function, each slack variable represents the amount of error that the classifier can tolerate for a given data sample. The trade-off parameter *γ* controls relative importance of the two components of the objective function. For instance, when *γ ≫* 1, misclassification of individual points is highly penalized. This is called “Hard Margin SVM”. In contrast, a “Soft Margin SVM”, which is the case when *γ ≪* 1, is very lenient towards misclassification of a few individual points as long as most data points are well separated. 

QUESTION 8: (TF-IDF ONLY) Compare and contrast hard-margin and soft-margin linear SVMs: 10  
• Train two linear SVMs: 

– Train one SVM with *γ* \= 2000 (hard margin), another with *γ* \= 0*.*0005 (soft margin). – Plot the ROC curve, report the confusion matrix and calculate the accuracy, recall, precision and F-1 score of both SVM classifiers on the testing set. Which one performs better? What about for *γ* \= 100000? 

– What happens for the soft margin SVM? Why is the case? Analyze in terms of the confusion matrix. 

∗ Does the ROC curve reflect the performance of the soft-margin SVM? Why? 

• Use cross-validation to choose *γ* (use average validation 3accuracy to compare): Using a 5-fold cross-validation, find the best value of the parameter *γ* in the range *{*10*k| −* 3 *≤ k ≤* 6*, k ∈* Z*}*. Again, plot the ROC curve and report the confusion matrix and calculate the accuracy, recall precision and F-1 score of this best SVM. 

Logistic Regression: Logistic regression is a probability model that can be used for binary classification. In logistic regression, a logistic function (*σ*(*ϕ*) \= 1*/*(1 \+ exp (*−ϕ*))) acting on a linear function of the features (*ϕ*(x) \= wTx \+ *b*) is used to calculate the probability that a data point belongs to a particular binary class, and during the training process, parameters w and *b* that maximize the likelihood of predicting the correct labels on the training data are learned. 

One can also add a regularization term to the objective function, so that the goal of the training process is not only in maximizing the likelihood, but also in minimizing the regularization term, which is often some norm of the parameter vector w. Adding regularization helps prevent ill conditioned results and over-fitting, and facilitates generalization. A coefficient is used to control the trade-off between maximizing likelihood and minimizing the regularization term. 

QUESTION 9: (TF-IDF ONLY) Evaluate a logistic classifier: 

• Train a logistic classifier without regularization (you may need to come up with some way to approximate this if you use sklearn.linear model.LogisticRegression); plot the ROC curve and report the confusion matrix and calculate the accuracy, recall precision and F-1 score of this classifier on the testing set. 

• Find the optimal regularization coefficient: 

– Using 5-fold cross-validation on the dimension-reduced-by-SVD training data, find the op timal regularization strength in the range *{*10*k|−*5 *≤ k ≤* 5*, k ∈* Z*}* for logistic regression with L1 regularization and logistic regression with L2 regularization, respectively. 

– Compare the performance (accuracy, precision, recall and F-1 score) of 3 logistic classi fiers: w/o regularization, w/ L1 regularization and w/ L2 regularization (with the best parameters you found from the part above), using test data. 

– How does the regularization parameter affect the test error? How are the learnt coeffi cients affected? Why might one be interested in each type of regularization? – Both logistic regression and linear SVM are trying to classify data points using a linear decision boundary. What is the difference between their ways to find this boundary? Why do their performances differ? Is this difference statistically significant? 

3Validation is done on a subset of the previously obtained training data; NEVER on the testing data. k-fold CV conventionally means that the 5 folds are chosen without replacement \- so each data point has a chance to be in the validation set. The same train test split function used to splice the larger dataset can be used to splice the training dataset into a training set per batch and a small validation set. 

11  
Na¨ıve Bayes Model: Scikit-learn provides a suite of Na¨ıve Bayesian classifiers including MultinomialNB, BernoulliNB, and GaussianNB. Na¨ıve Bayes classifiers use the assumption that features are statistically independent of each other when conditioned by the class the data point belongs to, in order to simplify the calculation for the Maximum a posteriori (MAP) estimation of the labels. That is, 

*P*(*xi| y, x*1*, . . . , xi−*1*, xi*\+1*, . . . , xm*) \= *P*(*xi| y*) *i ∈ {*1*, . . . , m}* 

where *xi*’s are features and *y* is the label of the data point. The MultinomialNB, BernoulliNB, and GaussianNB use different underlying probability models. 

QUESTION 10: (TF-IDF ONLY) Evaluate and profile a Na¨ıve Bayes classifier: Train a GaussianNB classifier; plot the ROC curve and report the confusion matrix and calculate the accuracy, recall, precision and F-1 score of this classifier on the testing set. 

Grid Search of Parameters 

Now we have gone through the complete process of training and testing individual parts of an end-to-end pipeline that performs binary classification. 

*Optimizing the hyperparameters for individual parts however does not imply that serially com bining these optimized parts creates the optimal end-to-end pipeline.* In this section, we combine everything we have done in previous sections into a GridSearch task. 

In a “grid search”, each hyperparameter to be tuned is placed along one axis of a grid. And the validation accuracy is compared for each combination of hyperparameters \- essentially filling out the grid. 

Note: This part of the project takes a long time to run because the number of options at each stage of the classification pipeline increases the number of possibilities combinatorially. Please give yourself and your computer time to complete this task. 

QUESTION 11: (IF-IDF) In this part, you will attempt to find the best model for binary classi fication. 

• Construct a Pipeline that performs feature extraction, dimensionality reduction and classifi cation; 

• The evaluation of each combination is performed with 5-fold cross-validation (use the average validation set accuracy across folds). 

• In addition to any other hyperparameters you choose, your gridsearch must at least include: 12  
Table 1: Minimum set of hyperparameters to consider for pipeline comparison Module Options 

Loading Data Clean the data 

Feature Extraction min df \= 2 vs 5 while constructing the vocabulary; AND use Lemmatization vs Stemming as a compression module 

Dimensionality Reduction LSI (*k* \= \[5*,* 30*,* 100\]) vs NMF (*k* \= \[5*,* 30*,* 100\]) SVM with the best *γ* previously found 

vs 

Classifier   
Logistic Regression: L1 regularization vs L2 regularization, with the best regularization strength previously found 

vs 

GaussianNB 

Note: You can once again find the optimal hyperparameters for each classifier, but this is not *required*. 

Other options Use default 

• What are the 5 best combinations? Report their performances on the testing set. Hint: see these links for useful libraries: Examples and some more examples. 

Representation Comparison (TF–IDF vs Pretrained Embeddings) 

QUESTION 12: Compare representations: TF–IDF vs. GLoVE vs. LLM encoder (binary root label). 

Choose one linear classifier (either Linear SVM or Logistic Regression) and keep it fixed across all embeddings. Compare at least the following document representations: 

• TF–IDF \+ LSI, 

• GLoVE-based document embeddings, 

• LLM encoder document embeddings. 

For each representation, report the confusion matrix, accuracy, precision, recall, and F1 on the test set. Briefly explain any performance differences you observe (e.g., OOV effects for GLoVE, contextualization for Transformer embeddings). 

Note on compute and fairness. In the TF–IDF pipeline above, you performed an end-to end GridSearch over multiple modules (feature extraction, dimensionality reduction, classifier), which can significantly improve performance. For pretrained embeddings (GLoVE and LLM encoder), we will *not* run an equally large GridSearch to keep compute reasonable. Therefore, the comparison is not perfectly “apples-to-apples”. 

Visualize the set of normalized GLoVE-based embeddings of the documents with their binary labels in a 2D plane using the UMAP library. Similarly generate a set of normalized random vectors of the same dimension as GLoVE and visualize these in a 2D plane with UMAP. 

13  
QUESTION 13: Compare and contrast the two visualizations. Are there clusters formed in either or both of the plots? We will pursue the clustering aspect further in the next project. 

Visualize the set of normalized GLoVE-based embeddings of the documents with their binary labels in a 2D plane using the UMAP library. Similarly generate a set of normalized random vectors of the same dimension as GLoVE and visualize these in a 2D plane with UMAP. 

QUESTION 14: Compare and contrast the two visualizations. Are there clusters formed in either or both of the plots? We will pursue the clustering aspect further in the next project. 

Multiclass Classification 

So far we focused on binary classification using root label. In this part, we move to a 10- classes multiclass setting using leaf label. You should reuse the same document em beddings you built earlier (TF–IDF is required; GLoVE / LLM embeddings are optional extensions). 

Some classifiers perform the multiclass classification inherently. As such, na¨ıve Bayes algorithm finds the class with the maximum likelihood given the data, regardless of the number of classes. In fact, if the probability of each class label is computed in the usual way, then the class with the highest probability is picked; that is 

*c*ˆ \= arg min *c∈C*   
*P*(*c |* x) 

where *c* denotes a class to be chosen, and ˆ*c* denotes the optimal class. 

For SVM, however, one needs to extend the binary classification techniques when there are multiple classes. We typically implemented using one of two strategies: 

• One-vs-One (OvO): train a binary classifier for every pair of classes (a total of *|C|*2  classifiers) and predict by majority vote. In case there is more than one class with the highest vote, the class with the highest total classification confidence levels in the binary classifiers is picked. 

• One-vs-Rest (OvR): train one binary classifier per class (a total of *|C|* classifiers), where each classifier distinguishes one class from the union of all others. Note: OvR can be sensitive to class imbalance, so you may need to handle imbalance explicitly (e.g., class weighting or resampling). 

QUESTION 15: In this part, we aim to learn classifiers for the 10 classes in leaf label. 

(a) Representation. Use TF–IDF features for this section (you may use TF–IDF+LSI with *k* \= 25, or your best TF–IDF pipeline from GridSearch). Repeat part (b) using your GLoVE and/or LLM encoder document embeddings. 

(b) Train multiclass models and evaluate. Train and evaluate: 

• a Na¨ıve Bayes classifier (choose an appropriate variant and briefly justify; e.g., MultinomialNB is commonly used for TF–IDF, while GaussianNB may be used for dense embeddings), • a multiclass SVM with OvO, 

• a multiclass SVM with OvR. 

14  
Report the confusion matrix and compute: accuracy, and macro-averaged precision/recall/F1.4 

(c) Confusion matrix ordering and interpretation. Your confusion matrix should be 10 *×* 10\. Use the following fixed label order: 

map\_row\_to\_class \= {   
0:"basketball", 1:"baseball", 2:"tennis", 3:"football", 4:"soccer", 5:"forest fire", 6:"flood", 7:"earthquake", 8:"drought", 9:"heatwave" } 

Do you observe any structure in the confusion matrix (e.g., blocks along the diagonal)? What might that imply about which classes are easy or hard to separate? 

(d) Label merging experiment. Based on the confusion matrix, propose a small set of labels to merge into a larger label (explain why). Recompute the confusion matrix and accuracy for both OvO and OvR. How does performance change? 

(e) Class imbalance. Does class imbalance affect the OvR performance before and after merging? Apply one concrete mitigation (e.g., class weight="balanced" for SVM, or resampling on the training set), then recompute the confusion matrix and accuracy for OvO and OvR and compare. 

When Static Representations Fail 

In the earlier parts of this project, we studied document classification using *static text repre sentations*, such as bag-of-words, TF–IDF, and pretrained word embeddings like GLoVe. These methods map text to vectors without explicitly modeling how meaning changes with context. TF–IDF treats words as independent tokens and ignores word order, while GLoVe assigns one fixed embedding per word regardless of how the word is used in a sentence. 

For example, consider the word *bank*: 

*He deposited money at the bank.*   
*He sat by the river bank.* 

Although *bank* has two clearly different meanings here, TF–IDF represents both occurrences with the same token feature, and GLoVe returns the same vector for *bank* in both sentences. As a result, any document representation built from these static features (e.g., counts, TF–IDF scores, or averaging word vectors) cannot directly encode which sense of *bank* is intended. This limitation is often acceptable for *topic-level* document classification (where many other words provide strong signals), but it becomes critical for tasks where labels depend on *word order, structure, and context*. 

In this section, we move to sentence-pair classification, where each data point consists of two text segments and a label indicating whether the two sentences have the same meaning. This task highlights a key modern NLP lesson: 

*There exist tasks where lexical overlap is high but semantics differ, so static word representations such as bag-of-words, TF–IDF, or GLoVe are insufficient.* 

4For multiclass problems, precision/recall/F1 require an averaging scheme. Use average="macro" unless stated oth erwise. 

15  
Solving such tasks requires modeling not only the meaning of individual words, but also how meaning arises from *word order, structure, and context*. In other words, the interaction between words is critical. 

To study this limitation directly, we use the PAWS dataset (Paraphrase Adversaries from Word Scrambling). In PAWS, sentence pairs often share many of the same words, yet differ in meaning due to changes in word order or syntactic structure. As a result, models based on static representations struggle, motivating the use of *contextual* language models. 

Compute note: 

• You should be able to finish this section with the free-version of the google colab. 

• Use the Hugging Face datasets library and transformers library for loading dataset and pretrained models. 

Please refer to the helper code for related usage. 

QUESTION 16: PAWS Benchmark: Data Inspection \+ GLoVe Baseline Load the dataset using: 

from datasets import load dataset *,* ds \= load dataset("paws","labeled final") 

Each example contains sentence1, sentence2, and a binary label label (1 \= paraphrase, 0 \= not paraphrase). 

(a) Dataset inspection. Report the number of examples in train, validation, and test. Also report the label distribution in each split. 

(b) Lexical overlap analysis. For each pair in the text split, compute a simple lexical overlap score, such as Jaccard similarity between the sets of lowercased word tokens in sentence1 and sentence2. Plot the overlap score histogram separately for label 0 and label 1 (two curves/histograms). Briefly interpret and explain: why might bag-of-words features struggle on this dataset? 

(c) GloVe baseline. Train a Logistic Regression (or Linear SVM) classifier using pretrained GloVe embeddings only. For each sentence, compute a fixed-length sentence vector (The same way you do for Question 11). Treat the two sentences separately: compute one embedding for sentence1 and one embedding for sentence2, Construct pair features using a standard recipe such as (you don’t need to follow this, please explicitly write down in your report about your choice of constructing features): 

\[*u, v, |u − v|, u ⊙ v*\] 

Evaluate on the test split and report: 

• accuracy and F1 score, 

• confusion matrix. 

Transformer Models, Bi-encoders, and Cross-encoders Transformer-based language mod els represent text using self-attention, a mechanism that allows each token to attend to all other tokens in a sequence. Unlike bag-of-words models, which ignore word order and long-range de pendencies, Transformers can explicitly model syntactic structure, word order, and contextual interactions between words. 

16  
When applying Transformers to sentence-pair classification tasks (such as our paraphrase de tection), there are two common design choices: 

• Bi-encoder (dual-encoder). Each sentence is encoded *independently* into a fixed-length vector using the same Transformer encoder. The two vectors are then combined using a simple function (e.g., concatenation, absolute difference, or element-wise product), fol lowed by a lightweight classifier. 

Bi-encoders are computationally efficient and allow embeddings to be precomputed. How ever, since the two sentences do not interact during encoding, bi-encoders may struggle with tasks that depend on fine-grained word alignment or word order. 

• A Single Cross-encoder. The two sentences are concatenated and passed *jointly* into a single Transformer. Self-attention layers operate across both sentences, allowing the model to directly compare words and phrases across the sentence pair. 

Cross-encoders are typically more accurate on semantic comparison tasks, but they are computationally more expensive because each sentence pair must be processed together at inference time. 

Note that the encoders we use in this question are task-specific Transformers trained for repre sentation generation, not a general instruction-following language model (not the true “LLM” we are using nowadays). 

In the next question, you will empirically compare these two approaches on the PAWS dataset and analyze how architectural choices affect performance, robustness, and efficiency. 

QUESTION 17: Transformer Approaches on PAWS: Bi-encoder vs Cross-encoder 

Note: If you are using Google Colab, make sure you change the runtime to GPU (Tesla T4 is sufficient)\! 

(a) Bi-encoder baseline (no fine-tuning). Choose a small pretrained sentence embedding model (e.g., sentence-transformers/all-MiniLM-L6-v2). Compute embeddings *u* \= enc(sentence1) and *v* \= enc(sentence2). Construct pair features using a standard recipe such as (you don’t need to follow this, please explicitly write down in your report about your choice of constructing features): 

\[*u, v, |u − v|, u ⊙ v*\] 

Train Logistic Regression (or Linear SVM) on the train split, tune *C* on validation, and report test accuracy/F1 and confusion matrix. Also evaluate on the same “high-overlap” subset from Question 14(c). 

(b) Cross-encoder fine-tuning. Fine-tune a small pretrained Transformer encoder (e.g. distilbert base-uncased) for sequence-pair classification using AutoModelForSequenceClassification. To keep compute manageable, train on full training set for only 1–2 epochs. Use the validation split for model selection (e.g., learning rate in *{*5*×*10*−*5*,* 2*×*10*−*5*}*). Report test accuracy/F1 and confusion matrix. 

(c) Interpretation. You might find that the result from part (b) is much better than from part (a). Give at least two interpretations/explaninations why we are expecting such performances. 

(d) Compare all models. Create a table comparing GLoVe (Question 16), bi-encoder (17a), and cross-encoder (17b) on: 

• overall test accuracy/F1, 

• approximate inference time per 1000 pairs (rough estimate is fine). 

17  
Large Language Models (LLMs) and Prompt-based Inference Large Language Models (LLMs) are Transformer-based models trained on massive text corpora using a next-token pre diction objective. Through this training, LLMs acquire broad linguistic and world knowledge, and can perform many tasks by following natural language instructions (*prompting*), often without task-specific fine-tuning. 

Despite their versatility, LLMs are not optimized for all downstream tasks. In particular, instruction-tuned LLMs are designed to generate coherent and helpful text, rather than to act as calibrated decision functions for fine-grained classification problems. As a result, LLM performance can be sensitive to prompt wording, label naming, and output format, and may be less reliable than smaller, task-specific models trained directly for the target objective. 

In this question, you will evaluate a modern open-source instruction-tuned LLM on the PAWS paraphrase detection task using prompt-based inference only. You will compare its performance and robustness against the trained Transformer models from Question 15, and analyze the trade-offs between general-purpose instruction following and task-specific model design. 

QUESTION 18: Prompt-based Paraphrase Classification with a Small Instruction Model 

Note: If you are using Google Colab, make sure you change the runtime to GPU (Tesla T4 is sufficient)\! 

This question explores whether prompting an instruction-tuned model can solve PAWS with out task-specific fine-tuning. You must use an open-source model runnable (no API calls), e.g., Qwen/Qwen3-4B-Instruct-2507 or meta-llama/Llama-3.2-3B-Instruct. 

(a) Subset selection. Create a balanced subset of 200 examples from the PAWS test split (100 paraphrase, 100 not paraphrase). Keep this subset fixed for all parts of this question. 

(b) Zero-shot prompt. Write a prompt that asks the model to decide whether the two sen tences are paraphrases. Require the model to output only one token/word: paraphrase or not paraphrase. You might need to parse the output if the model gives additional text. Report accuracy and a confusion matrix on the 200-example subset. (If the model outputs extra tokens, parse the first valid label token.) 

(c) Few-shot prompt. Add 4–6 labeled examples taken only from the training split (do not use validation/test labels), and repeat the evaluation. Report accuracy and a confusion matrix. 

(d) Compare prompting vs fine-tuning. Compare the best prompting result to your best trained model from Question 17 (bi-encoder or cross-encoder) on the same 200 examples. Discuss trade-offs in accuracy, runtime, and reproducibility. 

In your report: Include your prompts, along with the model name and decoding parameters. 

Submission 

Your submission should be made to both of the two places: BruinLearn and Gradescope within BruinLearn. 

BruinLearn Please submit a zip file containing your report, and your codes with a readme file on how to run your code to CCLE. The zip file should be named as 

“Project1 UID1 UID2 ... UIDn.zip” 

18  
where UIDx’s are student ID numbers of the team members. Only one submission per team is required. If you have any questions, please ask on Piazza or through email. Piazza is preferred. 

Gradescope Please submit your report to Gradescope as well. Please specify your group members in Gradescope. It is very important that you assign each part of your report to the question number provided in the Gradescope template. 

FAQ 

• My NMF objective function is not converging to a minimum fast/it is timing out. Help\!: If the iterative algorithm is taking too long to converge, please increase the default tolerance parameter and/or reduce the maximum number of iterations that the algorithm can run for. 

• My Gridsearch is taking too long. Help\!: If the GridSearch takes too long, you are welcome to use RandomizedSearch instead that samples the parameters in the grid space instead of running the experiments exhaustively. Note that we are not responsible for the correctness of the randomized search; i.e if the sampling is too low, you are not likely to get a set of parameters that are truly optimal. 

• In Q9, how many classes should we merge? Scan your confusion matrices from the previous sections to see if any *pair* of classes stand out as being similar. Of course the combined label *needs to make semantic sense as well*; there is no use in combining all the classes into 1 for example, and claiming that the performance of your classifier is optimal. I recommend finding a pair of labels *within* a binary class that can be merged. 

• I am finding it difficult to run experiments on my local machine. You are highly encouraged to learn to use Google Colab for your projects in this course. While Project 1 is doable on your local machine, GridSearch is expensive and will take on average 4 hours to complete (anywhere from 1/2 hour to 11 hours have been reported). Furthermore, future projects will occasionally use Neural Networks which are optimized to run on GPUs. These are provided for free on Google Colab. 

19