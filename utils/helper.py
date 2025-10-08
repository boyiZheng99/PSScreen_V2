
import numpy as np

def get_word_file(data='retinal_disease'):

    if data == 'retinal_disease':
        WordFilePath = '../retinal_word_embedding_300_expert_knowledge_DR5.npy'      
        WordFile = np.load(WordFilePath)
    elif data == 'cxr':
        WordFilePath = '../cxr_word_embedding_300.npy'      
        WordFile = np.load(WordFilePath)

    return WordFile

