# Artificial intelligence

Artificial intelligence (AI) is the field of building computer systems that do tasks which normally need human intelligence, such as understanding language, recognising pictures and making decisions. Most AI in use today is machine learning.

# Machine learning

Machine learning is a way of programming where the computer learns rules from examples instead of being given the rules. The three main kinds are supervised learning, unsupervised learning and reinforcement learning.

# Supervised learning

Supervised learning uses examples that already have the right answer, called labels. The model learns to predict the label of new examples. Predicting a category is called classification and predicting a number is called regression.

# Unsupervised learning

Unsupervised learning looks for structure in data that has no labels. Clustering, which groups similar examples, and dimensionality reduction are the most common forms.

# Reinforcement learning

In reinforcement learning an agent learns by trial and error. It takes actions, receives rewards or penalties, and gradually prefers the actions that lead to more reward. It is used in games, robotics and for tuning language models.

# Deep learning

Deep learning is machine learning with neural networks that have many layers. Each layer turns its input into a slightly more useful representation, so the network can learn directly from raw pixels, sound or text.

# Neural network

A neural network is a chain of layers. Each layer multiplies its input by learned weights and passes the result through a simple non-linear function. Training adjusts the weights so that the error on the training examples becomes smaller.

# Gradient descent and backpropagation

Gradient descent is the method that trains neural networks. Backpropagation calculates how much each weight contributed to the error, and gradient descent then moves every weight a small step in the direction that reduces the error. The size of the step is the learning rate.

# Convolutional neural network (CNN)

A convolutional neural network slides small filters over an image, so the same pattern is recognised wherever it appears. Early layers respond to edges and later layers to shapes and objects. CNNs are widely used for image recognition.

# Transformer and attention

A transformer is the neural network design behind modern language models. Its key part is attention, which lets every word look at all other words and decide which of them matter for its meaning.

# Large language model (LLM)

A large language model is a transformer trained to predict the next token in a huge amount of text. By repeating that prediction it can write, answer questions and summarise. It can also state false things with confidence, which is called hallucination.

# Token and tokenizer

A tokenizer splits text into tokens, the small pieces a language model works with. A token can be a whole word, part of a word or a single character. Byte-pair encoding builds the list of tokens by repeatedly joining the pair that occurs most often.

# Temperature

Temperature controls how random a language model is when it picks the next token. A low temperature makes it choose the most likely token almost every time. A high temperature gives more varied text and more mistakes.

# Retrieval-augmented generation (RAG)

Retrieval-augmented generation first searches a collection of documents for relevant passages and then lets a language model write the answer from them. It keeps answers up to date, reduces hallucination and makes it possible to show sources.

# Diffusion and flow matching

Diffusion and flow matching models create images by starting from random noise and removing it step by step. In flow matching the network learns the direction in which each pixel should move at every moment to turn noise into an image.

# Overfitting

Overfitting means that a model has memorised its training examples and does poorly on new ones. You can spot it when the training score is much better than the validation score. More data, a simpler model, regularisation, dropout and early stopping all help.

# Training, validation and test sets

The training set is used to fit the model, the validation set to choose settings, and the test set is used once at the end to estimate how well the model does on new data. If the test set influences any choice, its score becomes too optimistic.

# Data leakage

Data leakage happens when information that would not be available at prediction time gets into training. A typical example is filling in missing values with the average of the whole table before splitting it. Leakage makes test scores look better than real performance.

# Cross-validation

Cross-validation splits the training data into several parts and trains several times, each time checking on a different part. The average score is more reliable than a single split, especially when there is little data.

# Accuracy, precision and recall

Accuracy is the share of all predictions that are right. Precision is the share of positive predictions that are right, and recall is the share of real positives that were found. F1 combines precision and recall. When one class is rare, accuracy alone is misleading.

# Python

Python is the most used programming language for machine learning. Common libraries are NumPy for arrays, pandas for tables, scikit-learn for classic machine learning and PyTorch for neural networks.

# মেশিন লার্নিং কী

মেশিন লার্নিং হলো এমন পদ্ধতি যেখানে কম্পিউটারকে নিয়ম বলে দেওয়া হয় না, সে উদাহরণ দেখে নিজেই নিয়ম শেখে। এর প্রধান তিন ধরন হলো সুপারভাইজড, আনসুপারভাইজড ও রিইনফোর্সমেন্ট লার্নিং।

# ডিপ লার্নিং কী

ডিপ লার্নিং হলো অনেক স্তরের নিউরাল নেটওয়ার্ক দিয়ে করা মেশিন লার্নিং। ছবি, শব্দ বা লেখা থেকে এটি সরাসরি শিখতে পারে।

# কৃত্রিম বুদ্ধিমত্তা কী

কৃত্রিম বুদ্ধিমত্তা (AI) হলো এমন কম্পিউটার ব্যবস্থা তৈরির বিদ্যা যা ভাষা বোঝা, ছবি চেনা বা সিদ্ধান্ত নেওয়ার মতো কাজ করতে পারে, যেসব কাজে সাধারণত মানুষের বুদ্ধি লাগে।
