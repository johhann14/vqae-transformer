class VQGANConfig():
    def __init__(self, **kwargs):
        for k,v in kwargs.items():
            setattr(self, k, v)

class GPTConfig:    
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

class DataConfig():
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)