from dna2vec.multi_k_model import MultiKModel
import os

DNA2VEC_PATH = os.path.join(os.path.dirname(__file__), '..', 'dna2vec', 'pretrained',
                            'dna2vec-20161219-0153-k3to8-100d-10c-29320Mbp-sliding-Xat.w2v')

def load_dna2vec_model():
    return MultiKModel(DNA2VEC_PATH)

def get_kmer_embedding(model, kmer):
    return model.vector(kmer)