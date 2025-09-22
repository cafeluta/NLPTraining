# Punctuation removal
import re

# Natural Language Toolkit
import nltk
nltk.download("punkt_tab")  # used for sentences
nltk.download("stopwords")  # used for stop words
nltk.download("wordnet")  # used for lemmatization
nltk.download("omw-1.4")  # used for stemming
nltk.download("averaged_perceptron_tagger_eng") # used for POS
nltk.download("maxent_ne_chunker_tab")  # used for POS
nltk.download("words")  # used for NER ( named entity recognition )


# NLTK sentences
from nltk.tokenize import sent_tokenize
# NLTK words
from nltk.tokenize import word_tokenize
# NLTK stop-words
from nltk.corpus import stopwords
# NLTK stemming
from nltk.stem.porter import PorterStemmer
# NLTK lemmatization
from nltk.stem.wordnet import WordNetLemmatizer
# NLTK POS
from nltk import pos_tag
# NLTK NER
from nltk import ne_chunk


## original text
text = "Millions of people across the UK and beyond have celebrated the coronation of King Charles III - a symbolic ceremony combining a religious service and pageantry. The ceremony was held at Westminster Abbey, with the King becoming the 40th reigning monarch to be crowned there since 1066. Queen Camilla was crowned alongside him before a huge parade back to Buckingham Palace. Here's how the day of splendour and formality, which featured customs dating back more than 1,000 years, unfolded."

## all sentences
sentences = sent_tokenize(text)

## removing punctuation from 3rd sentece 
text = re.sub(r"[^a-zA-Z0-9 ]", "", sentences[2])

## tokenization
words = word_tokenize(text)

## removing stop words
words = [w for w in words if w not in stopwords.words('english')]

## STEMMING
# stemmed = [PorterStemmer().stem(w) for w in words]
# print(stemmed)

## LEMMATIZING
lemmatized = [WordNetLemmatizer().lemmatize(w) for w in words]

## POS
# print(pos_tag(words))

## NER
text = "Millions of people across the UK and beyond have celebrated the coronation of King Charles III - a symbolic ceremony combining a religious service and pageantry. The ceremony was held at Westminster Abbey, with the King becoming the 40th reigning monarch to be crowned there since 1066. Queen Camilla was crowned alongside him before a huge parade back to Buckingham Palace. Here's how the day of splendour and formality, which featured customs dating back more than 1,000 years, unfolded."
ner_tree = ne_chunk(pos_tag(word_tokenize(text)))
print(ner_tree)