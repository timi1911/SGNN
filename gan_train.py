import os
import logging
import datetime
import torch
from random import sample, random
import json
from config import config, overwrite_config_with_args, dump_config
from read_data import index_ent_rel, graph_size, read_data
from data_utils import heads_tails, inplace_shuffle, batch_by_num
from trans_e import TransE
from distmult import DistMult
from logger_init import logger_init
from select_gpu import select_gpu
from corrupter import BernCorrupterMulti

# Initialize logger
logger_init()

# Set default configuration file
DEFAULT_CONFIG_PATH = "config_weiji-baidu.yaml"

default_config = config()
with open(DEFAULT_CONFIG_PATH, 'r') as f:
    import yaml
    config_data = yaml.safe_load(f)
    for key, value in config_data.items():
        setattr(default_config, key, value)

# Set GPU device
torch.cuda.set_device(select_gpu())

default_config.g_config = 'TransE'
default_config.d_config = 'DistMult'
dump_config()

#task_dir = default_config.task.dir
task_dir = default_config["task"]["dir"]

# logger_init()
# torch.cuda.set_device(select_gpu())
# overwrite_config_with_args()
# dump_config()
#
# task_dir = config().task.dir
# kb_index = index_ent_rel(os.path.join(task_dir, 'train.txt'),
#                          os.path.join(task_dir, 'valid.txt'),
#                          os.path.join(task_dir, 'test.txt'))
# n_ent, n_rel = graph_size(kb_index)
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

def read_sup_pairs(file_path):
    aligned_pairs = []
    with open(file_path, 'r', encoding='utf-8-sig') as file:
        for line in file:
            parts = line.strip().split()
            if len(parts) == 2:
                aligned_pairs.append((int(parts[0]), int(parts[1])))
    return aligned_pairs

aligned_pairs = read_sup_pairs(os.path.join(task_dir, 'sup_pairs'))

def calculate_n_ent_n_rel(train_data, valid_data, test_data):
    # 获取所有唯一的实体和关系 ID
    all_entities = set(train_data[0] + train_data[2] + valid_data[0] + valid_data[2] + test_data[0] + test_data[2])
    all_relations = set(train_data[1] + valid_data[1] + test_data[1])

    n_ent = max(all_entities) + 1  # 实体ID最大值加1即为实体数量
    n_rel = max(all_relations) + 1

    return n_ent, n_rel

# 获取 n_ent、n_rel 以及 ID 映射
n_ent, n_rel = calculate_n_ent_n_rel(train_data, valid_data, test_data)

models = {'TransE': TransE,  'DistMult': DistMult}
# gen_config = config()[config().g_config]
# dis_config = config()[config().d_config]
# gen = models[config().g_config](n_ent, n_rel, gen_config)
# dis = models[config().d_config](n_ent, n_rel, dis_config)
# Load generator and discriminator configurations
gen_config = default_config[default_config.g_config]
dis_config = default_config[default_config.d_config]

gen = models[default_config.g_config](n_ent, n_rel, gen_config)
dis = models[default_config.d_config](n_ent, n_rel, dis_config)

gen.load(os.path.join(task_dir, gen_config.model_file))
dis.load(os.path.join(task_dir, dis_config.model_file))

gen.load(os.path.join(task_dir, gen_config.model_file))
dis.load(os.path.join(task_dir, dis_config.model_file))

# train_data = read_data(os.path.join(task_dir, 'train.txt'), kb_index)
# inplace_shuffle(*train_data)
# valid_data = read_data(os.path.join(task_dir, 'valid.txt'), kb_index)
# test_data = read_data(os.path.join(task_dir, 'test.txt'), kb_index)
filt_heads, filt_tails = heads_tails(n_ent, train_data, valid_data, test_data)
valid_data = [torch.LongTensor(vec) for vec in valid_data]
test_data = [torch.LongTensor(vec) for vec in test_data]
tester = lambda: dis.test_link(valid_data, n_ent, filt_heads, filt_tails)
train_data = [torch.LongTensor(vec) for vec in train_data]

dis.test_link(test_data, n_ent, filt_heads, filt_tails)

#corrupter = BernCorrupterMulti(train_data, n_ent, n_rel, config().adv.n_sample)
corrupter = BernCorrupterMulti(train_data, n_ent, n_rel, default_config["adv"]["n_sample"])
src, rel, dst = train_data
n_train = len(src)
# n_epoch = config().adv.n_epoch
# n_batch = config().adv.n_batch
n_epoch = default_config["adv"]["n_epoch"]
n_batch = default_config["adv"]["n_batch"]

modelsave_dir="ganmodel/GEO/GEOAlign-1k"
mdl_name = 'gan_dis_' + datetime.datetime.now().strftime("%m%d%H%M%S") + '.mdl'
best_perf = 0
avg_reward = 0


# 生成负样本实体对四元组
def generate_samples(positive_negative_mapping, aligned_pairs):
    samples = []

    # 遍历 aligned_pairs 中的每一对正样本实体
    for positive_entity1, positive_entity2 in aligned_pairs:
        # 获取正样本实体1和正样本实体2对应的负样本实体列表
        negative_entities1 = positive_negative_mapping.get(positive_entity1, {}).get('negative', [])
        negative_entities2 = positive_negative_mapping.get(positive_entity2, {}).get('negative', [])

        # 如果没有负样本，跳过
        if not negative_entities1 or not negative_entities2:
            continue

        # 为每一对正样本实体，拼接负样本实体对，生成四元组
        for neg_entity1 in negative_entities1:
            for neg_entity2 in negative_entities2:
                samples.append((positive_entity1, positive_entity2, neg_entity1, neg_entity2))

    return samples

all_samples = []
for epoch in range(n_epoch):
    epoch_d_loss = 0
    epoch_reward = 0
    src_cand, rel_cand, dst_cand = corrupter.corrupt(src, rel, dst, keep_truth=True)

    for s, r, t, ss, rs, ts in batch_by_num(n_batch, src, rel, dst, src_cand, rel_cand, dst_cand, n_sample=n_train):
        #gen_step = gen.gen_step(ss, rs, ts, temperature=config().adv.temperature)
        gen_step = gen.gen_step(ss, rs, ts, temperature=default_config["adv"]["temperature"])
        src_smpl, dst_smpl, positive_negative_mapping = next(gen_step)

        # 生成负样本四元组
        samples = generate_samples(positive_negative_mapping, aligned_pairs)

        # 将生成的负样本四元组存储到全局列表
        all_samples.extend(samples)

        losses, rewards = dis.dis_step(s, r, t, src_smpl.squeeze(), dst_smpl.squeeze())
        epoch_reward += torch.sum(rewards)
        rewards = rewards - avg_reward
        gen_step.send(rewards.unsqueeze(1))
        epoch_d_loss += torch.sum(losses)

    avg_loss = epoch_d_loss / n_train
    avg_reward = epoch_reward / n_train
    #logging.info('Epoch %d/%d, D_loss=%f, reward=%f', epoch + 1, n_epoch, avg_loss, avg_reward)

    #if (epoch + 1) % config().adv.epoch_per_test == 0:
    if (epoch + 1) % default_config["adv"]["epoch_per_test"] == 0:
        perf = dis.test_link(valid_data, n_ent, filt_heads, filt_tails)
        if perf > best_perf:
            best_perf = perf
            #dis.save(os.path.join(config().task.dir, mdl_name))
            dis.save(os.path.join(modelsave_dir, mdl_name))

# 主逻辑执行完成后，将 all_samples 输出为 JSON 文件
if __name__ == "__main__":
    output_file = os.path.join(task_dir, 'all_samples.json')
    with open(output_file, 'w') as f:
        json.dump(all_samples, f)
    print(f"all_samples 已保存到 {output_file}")

#dis.load(os.path.join(config().task.dir, mdl_name))
dis.load(os.path.join(modelsave_dir, mdl_name))
dis.test_link(test_data, n_ent, filt_heads, filt_tails)


# # 后续操作，例如将所有四元组保存到文件
# output_file = os.path.join(task_dir, 'generated_samples1.txt')
# with open(output_file, 'w') as f:
#     for sample in all_samples:
#         f.write(f"{sample}\n")
# print(f"All samples saved to {output_file}")

