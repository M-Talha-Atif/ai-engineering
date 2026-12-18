import hashlib
import math
import re

STOPWORDS = {"a", "an", "the", "and", "or", "of", "to", "in", "on", "is", "are",
             "it", "for", "you", "your", "we", "can", "i", "do", "how", "what",
             "my", "be", "if", "with"}


class HashingEmbedder:
    # Turns text into a list of numbers (a vector) so texts can be compared.
    # Technique: the "hashing trick" (feature hashing), a bag of words.
    # It matches WORDS, not MEANING: "refund" vs "money back" scores 0.0.
    # A real embedding model understands meaning; it can replace this class
    # later because it only has to provide embed(text) -> list[float].
    #
    # Idea: imagine `dim` boxes (buckets). Every meaningful word is dropped
    # into one box chosen by a fixed formula. The counts in the boxes ARE the vector.
    #
    # The worked example below uses dim=8 and REAL bucket numbers from running
    # this code (the default dim of 256 gives different buckets).

    def __init__(self, dim: int = 256):
        # dim = how many buckets = the length of every vector we produce.
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        # Example input: "How do I get a Refund? Refund policy!"

        # Start with empty buckets, numbered 0..7: [0, 0, 0, 0, 0, 0, 0, 0]
        vector = [0.0] * self.dim

        # Lowercase, then keep only runs of letters/digits (punctuation vanishes):
        # -> ["how", "do", "i", "get", "a", "refund", "refund", "policy"]
        tokens = re.findall(r"[a-z0-9]+", text.lower())

        for token in tokens:
            # Skip filler words: how, do, i, a are stopwords.
            # Kept: "get", "refund", "refund", "policy"
            # Why: words like "the" and "is" appear in almost every sentence.
            # Counting them makes unrelated texts look similar. Measured:
            # "what is the password" vs "what is the shipping cost"
            #   scores 0.671 with stopwords kept, and 0.0 with them removed.
            if token in STOPWORDS:
                continue

            # word -> md5 -> huge number -> % dim -> a bucket from 0 to dim-1.
            # The same word ALWAYS gives the same bucket (md5 is stable;
            # Python's hash() is not, it changes on every run).
            # Real values for dim=8: get -> 7, refund -> 5, policy -> 6
            # No word list is stored; the formula is the "vocabulary".
            bucket = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % self.dim

            # Count the word in its bucket.
            # After all tokens: [0, 0, 0, 0, 0, 2, 1, 1]
            #                                   ^refund(x2)  ^policy  ^get
            vector[bucket] += 1

        # Normalise: scale so the vector's length is exactly 1.
        # The length comes from Pythagoras:
        # length = sqrt(2*2 + 1*1 + 1*1) = sqrt(6) = 2.449
        length = math.sqrt(sum(x * x for x in vector))

        # Only stopwords (e.g. "the and of") -> all zeros -> avoid dividing by 0.
        if length == 0:
            return vector

        # Divide every bucket by the length:
        # [0, 0, 0, 0, 0, 0.816, 0.408, 0.408]
        # Why: a long or repetitive chunk would otherwise have bigger numbers
        # and win unfairly. Measured with query "refund policy":
        #   "refund refund refund policy" raw dot = 4, "refund policy" raw dot = 2
        #   -> the repetitive one wins without normalising, though it is not
        #   the exact match. After normalising they score 0.894 and 1.0, so
        #   the exact match wins. With length 1, similarity depends on WHICH
        #   words are present, not how many words there are.
        #
        # How two vectors are compared later (in store.py): multiply bucket by
        # bucket and add up (dot product). With length-1 vectors this equals
        # cosine similarity: 1.0 = same words, 0.0 = nothing in common.
        #   "refund policy" -> [0, 0, 0, 0, 0, 0.707, 0.707, 0]
        #   dot with the vector above = 0.816*0.707 + 0.408*0.707 = 0.866  (similar)
        #   a text using only other buckets -> 0.0 (unrelated)
        #
        # Weakness: different words can share a bucket (a collision) and look
        # related when they are not. In our own docs with dim=256, "reset" and
        # "deletion" both land in bucket 41, and "shipping", "over" and "time"
        # all land in bucket 43. That is why we later use a min_score threshold.
        return [x / length for x in vector]
