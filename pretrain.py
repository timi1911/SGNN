import os
import logging
import torch
from corrupter import BernCorrupter, BernCorrupterMulti
from read_data import index_ent_rel, graph_size, read_data
from config import config, overwrite_config_with_args
from logger_init import logger_init
from data_utils import inplace_shuffle, heads_tails
from select_gpu import select_gpu
from trans_e import TransE
from distmult import DistMult

logger_init()
torch.cuda.set_device(select_gpu())
overwrite_config_with_args()

task_dir = config().task.dir

'''
kb_index = index_ent_rel(os.path.join(task_dir, 'train.txt'),
                         os.path.join(task_dir, 'valid.txt'),
                         os.path.join(task_dir, 'test.txt'))
n_ent, n_rel = graph_size(kb_index)

train_data = read_data(os.path.join(task_dir, 'train.txt'), kb_index)
inplace_shuffle(*train_data)
valid_data = read_data(os.path.join(task_dir, 'valid.txt'), kb_index)
test_data = read_data(os.path.join(task_dir, 'test.txt'), kb_index)
'''

# 修改后的 read_data 函数，直接读取 ID 格式的三元组
def read_data_with_ids(filename):
    src = []
    rel = []
    dst = []
    with open(filename, encoding='utf-8-sig') as f:
        for ln in f:
            #s, r, t = ln.strip().split('\t')[:3]
            s, r, t = ln.strip().split(' ')[:3]
            src.append(int(s))   # 头实体ID
            rel.append(int(r))   # 关系ID
            dst.append(int(t))   # 尾实体ID
    return src, rel, dst

# 读取 train、valid 和 test 数据，不再需要 kb_index
train_data = read_data_with_ids(os.path.join(task_dir, 'sample_train'))
inplace_shuffle(*train_data)

valid_data = read_data_with_ids(os.path.join(task_dir, 'sample_valid'))
test_data = read_data_with_ids(os.path.join(task_dir, 'sample_test'))


def calculate_n_ent_n_rel(train_data, valid_data, test_data):
    # 获取所有唯一的实体和关系 ID
    all_entities = set(train_data[0] + train_data[2] + valid_data[0] + valid_data[2] + test_data[0] + test_data[2])
    all_relations = set(train_data[1] + valid_data[1] + test_data[1])

    n_ent = max(all_entities) + 1  # 实体ID最大值加1即为实体数量
    n_rel = max(all_relations) + 1

    return n_ent, n_rel


# 获取 n_ent、n_rel 以及 ID 映射
n_ent, n_rel = calculate_n_ent_n_rel(train_data, valid_data, test_data)

heads, tails = heads_tails(n_ent, train_data, valid_data, test_data)
valid_data = [torch.LongTensor(vec) for vec in valid_data]
test_data = [torch.LongTensor(vec) for vec in test_data]
tester = lambda: gen.test_link(valid_data, n_ent, heads, tails)
train_data = [torch.LongTensor(vec) for vec in train_data]

mdl_type = config().pretrain_config
gen_config = config()[mdl_type]
if mdl_type == 'TransE':
    corrupter = BernCorrupter(train_data, n_ent, n_rel)
    gen = TransE(n_ent, n_rel, gen_config)
elif mdl_type == 'DistMult':
    corrupter = BernCorrupterMulti(train_data, n_ent, n_rel, gen_config.n_sample)
    gen = DistMult(n_ent, n_rel, gen_config)
gen.pretrain(train_data, corrupter, tester)
gen.load(os.path.join(task_dir, gen_config.model_file))
gen.mdl.eval()
with torch.no_grad():
    gen.test_link(test_data, n_ent, heads, tails)