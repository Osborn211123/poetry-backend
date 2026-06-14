import torch as t
import torch.nn as nn
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# 全局配置
class Config(object):
    max_gen_len = 100
    style = "豪放"
    prefix_map = {
        "豪放": "大江东去，浪淘尽，千古风流人物。",
        "婉约": "昨夜雨疏风骤，浓睡不消残酒。",
        "山水": "空山新雨后，天气晚来秋。",
        "边塞": "大漠孤烟直，长河落日圆。",
        "清雅": "疏影横斜水清浅，暗香浮动月黄昏。",
        "萧瑟": "枯藤老树昏鸦，小桥流水人家。",
        "田园": "采菊东篱下，悠然见南山。"
    }
    start_words = "深度学习"
    sentence_len = 5
    temperature = 0.6
    use_rhyme = True
    save_poem = True
    save_path = "poem_output.txt"
    device = t.device('cuda' if t.cuda.is_available() else 'cpu')

    @property
    def prefix_words(self):
        return self.prefix_map.get(self.style, self.prefix_map["豪放"])

opt = Config()

# 古诗模型定义
class PoetryModel(nn.Module):
    def __init__(self, voc_size, emb_dim=128, hid_dim=256):
        super(PoetryModel, self).__init__()
        self.hid_dim = hid_dim
        self.embeddings = nn.Embedding(voc_size, emb_dim)
        self.rnn = nn.LSTM(emb_dim, self.hid_dim, num_layers=2, dropout=0.2)
        self.linear = nn.Linear(self.hid_dim, voc_size)

    def forward(self, input, hidden=None):
        seq_len, batch_size = input.size()
        if hidden is None:
            h_0 = input.data.new(2, batch_size, self.hid_dim).fill_(0).float()
            c_0 = input.data.new(2, batch_size, self.hid_dim).fill_(0).float()
        else:
            h_0, c_0 = hidden
        embeds = self.embeddings(input)
        output, hidden = self.rnn(embeds, (h_0, c_0))
        output = self.linear(output.view(seq_len * batch_size, -1))
        return output, hidden

# 加载词典文件
def getData(pklfile):
    data = np.load(pklfile, allow_pickle=True)
    data, word2id, id2word = data['data'], data['word2id'].item(), data['id2word'].item()
    return data, word2id, id2word