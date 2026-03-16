import string
import os
import pickle
import math

from collections import defaultdict, Counter
from nltk.stem import PorterStemmer

from .search_utils import (
    BM25_B,
    BM25_K1,
    CACHE_DIR,
    DEFAULT_SEARCH_LIMIT,
    format_search_result,
    load_movies,
    load_stopWords,
)

class InvertedIndex:
    def __init__(self) -> None:
        self.index = defaultdict(set)
        self.docmap: dict[int, dict] = {}    
        self.index_path = os.path.join(CACHE_DIR, "index.pkl")
        self.docmap_path = os.path.join(CACHE_DIR, "docmap.pkl")
        self.doc_lengths = {}
        self.doc_lengths_path = os.path.join(CACHE_DIR, "doc_lengths.pkl")
        self.term_frequencies = defaultdict(Counter)
        self.term_frequencies_path = os.path.join(CACHE_DIR, "term_frequencies.pkl")
    
    def build(self) -> None:
        movies = load_movies()

        for movie in movies:
            doc_id = movie["id"]
            self.docmap[doc_id] = movie
            self.__add_document(doc_id, f"{movie['title']} {movie['description']}")            
    
    def save(self) -> None:
        os.makedirs(CACHE_DIR, exist_ok=True)

        with open(self.index_path, "wb") as f:
            pickle.dump(self.index, f)
            
        with open(self.docmap_path, "wb") as f:
            pickle.dump(self.docmap, f)

        with open(self.term_frequencies_path, "wb") as f:
            pickle.dump(self.term_frequencies, f)

        with open(self.doc_lengths_path, "wb") as f:
            pickle.dump(self.doc_lengths, f)

    def load(self) -> None:
        try:
            with open(self.index_path, "rb") as f:
                self.index = pickle.load(f)
        except FileNotFoundError:
            print("Index file not found. Please run the 'build' command first.")
            exit(1)
        
        try:
            with open(self.docmap_path, "rb") as f:
                self.docmap = pickle.load(f)
        except FileNotFoundError:
            print("Docmap file not found. Please run the 'build' command first.")
            exit(1)
        
        try:
            with open(self.term_frequencies_path, "rb") as f:
                self.term_frequencies = pickle.load(f)
        except FileNotFoundError:
            print("Term frequencies file not found. Please run the 'build' command first.")
            exit(1)

        try:
            with open(self.doc_lengths_path, "rb") as f:
                self.doc_lengths = pickle.load(f)
        except FileNotFoundError:
            print("Document lengths file not found. Please run the 'build' command first.")
            exit(1)

    def get_documents(self, term: str) -> list[int]:
        doc_ids = self.index.get(term, set())
        return sorted(list(doc_ids))

    def get_term_frequency(self, doc_id: int, term: str) -> int:
        tokens = tokenize_text(term)
        if not tokens:
            raise ValueError("Term must contain at least one valid token after preprocessing.")
        
        token = tokens[0]
        return self.term_frequencies[doc_id][token]

    def get_idf(self, term: str) -> float:
        tokens = tokenize_text(term)
        if not tokens:
            raise ValueError("Term must contain at least one valid token after preprocessing.")
    
        token = tokens[0]
        total_docs = len(self.docmap)
        doc_freq = len(self.get_documents(token))
        idf_value = math.log(total_docs + 1 / doc_freq + 1)
        return idf_value

    def get_tfidf(self, doc_id: int, term: str) -> float:
        tokens = tokenize_text(term)
        if not tokens:
            raise ValueError("Term must contain at least one valid token after preprocessing.")
    
        token = tokens[0]
        tf = self.get_term_frequency(doc_id, token)
        idf = self.get_idf(token)
        return tf * idf

    def get_bm25_idf(self, term: str) -> float:
        tokens = tokenize_text(term)
        if not tokens:
            raise ValueError("Term must contain at least one valid token after preprocessing.")
    
        token = tokens[0]
        total_docs = len(self.docmap)
        doc_freq = len(self.get_documents(token))
        bm25_value = math.log((total_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1)
        return bm25_value

    def get_bm25_tf(self, doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B) -> float:
        tf = self.get_term_frequency(doc_id, term)
        doc_length = self.doc_lengths.get(doc_id, 0)
        avg_length = self.__get_avg_doc_length()
        length_norm = 1 - b + b * (doc_length / avg_length if avg_length > 0 else 1)
        bm25_tf = (tf * (k1 + 1)) / (tf + k1 * length_norm)
        return bm25_tf

    def bm25(self, doc_id: int, term: str) -> float:
        bm25_tf = self.get_bm25_tf(doc_id, term)
        bm25_idf = self.get_bm25_idf(term)
        bm25_score = bm25_tf * bm25_idf
        return bm25_score
    
    def bm25_search(self, query: str, limit: int) -> list[dict]:
        query_tokens = tokenize_text(query)

        doc_scores = {}
        
        for doc_id in self.docmap:
            score = 0.0
            for token in query_tokens:
                score += self.bm25(doc_id, token)
            doc_scores[doc_id] = score

        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

        results = []
        for doc_id, score in sorted_docs[:limit]:
            doc = self.docmap[doc_id]
            formatted_result = format_search_result(
                doc_id=doc["id"],
                title=doc["title"],
                document=doc["description"],
                score=score,
            )
            results.append(formatted_result)

        return results
    
    def __add_document(self, doc_id: int, text: str) -> None:
        tokens = tokenize_text(text)
        for token in set(tokens):
            self.index[token].add(doc_id)
        
        self.doc_lengths[doc_id] = len(tokens)
        self.term_frequencies[doc_id].update(tokens)

    def __get_avg_doc_length(self) -> float:
        if not self.doc_lengths or len(self.doc_lengths) == 0:
            return 0.0
        
        total_length = sum(self.doc_lengths.values())
        avg_length = total_length / len(self.doc_lengths) if self.doc_lengths else 0.0
        return avg_length


def build_command() -> None:
    index = InvertedIndex()
    index.build()
    index.save()

def tf_command(doc_id: int, term: str) -> int:
    index = InvertedIndex()
    index.load()
    return index.get_term_frequency(doc_id, term)

def idf_command(term: str) -> float:
    index = InvertedIndex()
    index.load()
    return index.get_idf(term)

def tfidf_command(doc_id: int, term: str) -> float:
    index = InvertedIndex()
    index.load()
    return index.get_tfidf(doc_id, term)

def bm25_idf_command(term: str) -> float:
    index = InvertedIndex()
    index.load()
    return index.get_bm25_idf(term)

def bm25_tf_command(doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B) -> float:
    index = InvertedIndex()
    index.load()
    return index.get_bm25_tf(doc_id, term, k1, b)

def bm25_search_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
    index = InvertedIndex()
    index.load()
    return index.bm25_search(query, limit)

def search_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
    index = InvertedIndex()
    index.load()

    results = []
    query_tokens = tokenize_text(query)
    for token in query_tokens:
        doc_ids = index.get_documents(token)
        for doc_id in doc_ids:
            if doc_id not in [movie["id"] for movie in results]:                
                results.append(index.docmap[doc_id])
            if len(results) >= limit:
                break

    return results


def has_matching_token(query_tokens: list[str], title_tokens: list[str]) -> bool:
    for query_token in query_tokens:
        for title_token in title_tokens:
            if query_token in title_token:
                return True
    return False


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text


def tokenize_text(text: str) -> list[str]:
    stemmer = PorterStemmer()

    text = preprocess_text(text)
    tokens = text.split()
    valid_tokens = []
    for token in tokens:
        if token:
            valid_tokens.append(token)

    stop_words = load_stopWords()
    filtered_words = []
    for word in valid_tokens:
        if word not in stop_words:
            filtered_words.append(word)

    stemmed_words = []
    for word in filtered_words:
        stemmed_words.append(stemmer.stem(word))
           
    return stemmed_words
