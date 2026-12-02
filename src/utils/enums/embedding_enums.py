from enum import StrEnum

class Embedding(StrEnum):
    WORD2VEC = "Word2Vec"
    BERT = "BERT"
    GLOVE = "GloVe"